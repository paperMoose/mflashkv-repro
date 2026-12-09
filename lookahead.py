"""Training-free lookahead block selection on open models (MFlashKV paper, Fig 5a).

For each layer l >= 2, the "true" selection is the Top-k 16-token blocks scored with
layer l's own query against layer l's cached keys (max over heads and tokens in the
block). Early variants feed an earlier residual through layer l's input RMSNorm and
q-projection (and q_norm, RoPE), exactly as the paper's training-free baselines:

  1-A: pre-attention residual of layer l-1
  2-M: pre-MLP residual of layer l-2   (the paper's chosen tap point)
  2-A: pre-attention residual of layer l-2

Plus two reference points: prev-step (reuse the previous decode step's selection)
and random.

Metrics per (layer, variant), averaged over decode positions:
  omit     1 - |S_v & S_true| / k
  mass     share of the true attention probability that lands in S_v + pinned blocks
  out_err  relative L2 error of the attention output when attention is restricted to
           S_v + pinned blocks (renormalized), vs full attention
"""

import argparse
import json
import os
import sys
import time

import mlx.core as mx
import numpy as np
from mlx_lm import load
from mlx_lm.models.base import create_attention_mask
from mlx_lm.models.cache import make_prompt_cache

BLOCK = 16
TOPK = 128
SINK_BLOCKS = 1
LOCAL_BLOCKS = 4  # pinned tail, includes the partial current block
VARIANTS = ["true", "1-A", "2-M", "2-A"]


def load_text(name, tok, n_tokens):
    if name == "prose":
        text = open("data/mobydick.txt").read()
        text = text[text.find("CHAPTER 1. Loomings"):]
    elif name == "code":
        import sysconfig

        root = os.path.join(sysconfig.get_paths()["stdlib"], "asyncio")
        parts = []
        for f in sorted(os.listdir(root)):
            if f.endswith(".py"):
                parts.append(f"# ===== file: asyncio/{f} =====\n" + open(os.path.join(root, f)).read())
        text = "\n\n".join(parts)
    else:
        raise ValueError(name)
    ids = tok.encode(text)
    if len(ids) < n_tokens:
        raise ValueError(f"{name}: only {len(ids)} tokens")
    return ids[:n_tokens]


def queries_for(layer, resid, offset):
    """Layer `layer`'s attention queries computed from an arbitrary residual stream."""
    attn = layer.self_attn
    x = layer.input_layernorm(resid)
    B, L, _ = x.shape
    q = attn.q_proj(x).reshape(B, L, attn.n_heads, -1)
    if hasattr(attn, "q_norm"):
        q = attn.q_norm(q)
    q = q.transpose(0, 2, 1, 3)
    return attn.rope(q, offset=offset)  # (1, H, L, D)


def run(model_path, corpus, n_ctx, n_q, seed, out_path):
    model, tok = load(model_path)
    inner = model.model
    layers = inner.layers
    n_layers = len(layers)
    ids = load_text(corpus, tok, n_ctx)
    print(f"{model_path} {corpus}: {n_ctx} tokens, {n_layers} layers", flush=True)

    cache = make_prompt_cache(model)
    prefix, tail = ids[: n_ctx - n_q], ids[n_ctx - n_q :]
    t0 = time.time()
    chunk = 2048
    for s in range(0, len(prefix), chunk):
        x = mx.array(prefix[s : s + chunk])[None]
        model(x, cache=cache)
        mx.eval([c.state for c in cache])
    print(f"prefill {time.time()-t0:.0f}s", flush=True)

    # Final chunk: run layer by layer, keeping pre-attn (A) and pre-MLP (M) residuals.
    q_start = n_ctx - n_q
    h = inner.embed_tokens(mx.array(tail)[None])
    mask = create_attention_mask(h, cache[0])
    pre_attn, pre_mlp, attn_out = [], [], []
    for layer, c in zip(layers, cache):
        pre_attn.append(h)
        r = layer.self_attn(layer.input_layernorm(h), mask, c)
        attn_out.append(r)
        h = h + r
        pre_mlp.append(h)
        h = h + layer.mlp(layer.post_attention_layernorm(h))
        mx.eval(h, pre_attn[-1], pre_mlp[-1])

    T = n_ctx
    nb = (T + BLOCK - 1) // BLOCK
    pos = np.arange(q_start, T)
    cur_block = pos // BLOCK
    # Candidate historical blocks per query: exclude sink and the pinned local tail.
    blk = np.arange(nb)
    cand = (blk[None, :] >= SINK_BLOCKS) & (blk[None, :] <= (cur_block[:, None] - LOCAL_BLOCKS))
    pinned = (blk[None, :] < SINK_BLOCKS) | (blk[None, :] > (cur_block[:, None] - LOCAL_BLOCKS))
    pinned &= blk[None, :] <= cur_block[:, None]
    tok_causal = mx.array(np.arange(T)[None, :] <= pos[:, None])  # (Lq, T)
    rng = np.random.default_rng(seed)

    results = []
    for li in range(2, n_layers):
        layer = layers[li]
        attn = layer.self_attn
        K, V = cache[li].keys[..., :T, :], cache[li].values[..., :T, :]  # (1, Hkv, T, D)
        Hkv, D = K.shape[1], K.shape[3]
        H = attn.n_heads
        g = H // Hkv
        sources = {
            "true": pre_attn[li],
            "1-A": pre_attn[li - 1],
            "2-M": pre_mlp[li - 2],
            "2-A": pre_attn[li - 2],
        }
        sel, true_p, true_out = {}, None, None
        for v in VARIANTS:
            q = queries_for(layer, sources[v], q_start)  # (1, H, Lq, D)
            q = q.reshape(Hkv, g * n_q, D).astype(mx.float32)
            s = (q @ K[0].astype(mx.float32).transpose(0, 2, 1)) * attn.scale  # (Hkv, g*Lq, T)
            s = s.reshape(Hkv, g, n_q, T)
            s = mx.where(tok_causal[None, None], s, -mx.inf)
            pad = nb * BLOCK - T
            sp = mx.pad(s, [(0, 0), (0, 0), (0, 0), (0, pad)], constant_values=-mx.inf) if pad else s
            bscore = sp.reshape(Hkv, g, n_q, nb, BLOCK).max(axis=(0, 1, 4))  # (Lq, nb)
            bscore = np.array(bscore)
            bscore[~cand] = -np.inf
            sel[v] = np.argpartition(-bscore, TOPK, axis=1)[:, :TOPK]
            if v == "true":
                p = mx.softmax(s, axis=-1)
                true_p = p
                true_out = p.reshape(Hkv, g * n_q, T) @ V[0].astype(mx.float32)
                pb = mx.pad(p, [(0, 0), (0, 0), (0, 0), (0, pad)]) if pad else p
                # Sanity: recomputed attention must reproduce the model's own attention output.
                mine = attn.o_proj(true_out.reshape(H, n_q, D).transpose(1, 0, 2).reshape(1, n_q, H * D))
                ref = attn_out[li].astype(mx.float32)
                rel = float(mx.linalg.norm(mine - ref) / mx.linalg.norm(ref))
                assert rel < 0.05, f"layer {li}: recomputed attention off by {rel:.3f}"
                true_bmass = np.array(pb.reshape(Hkv, g, n_q, nb, BLOCK).sum(axis=4).reshape(H, n_q, nb))
        # References: previous decode step's selection, and random.
        sel["prev"] = np.concatenate([sel["true"][:1], sel["true"][:-1]], axis=0)
        sel["rand"] = np.stack([rng.choice(np.flatnonzero(cand[i]), TOPK, replace=False) for i in range(n_q)])

        row = {"layer": li}
        true_sets = [set(r) for r in sel["true"]]
        for v, S in sel.items():
            m = pinned.copy()
            m[np.arange(n_q)[:, None], S] = True  # (Lq, nb) blocks attended
            omit = 1 - np.mean([len(true_sets[i] & set(S[i])) / TOPK for i in range(n_q)])
            mass = (true_bmass * m[None]).sum(-1).mean()
            tm = mx.array(np.repeat(m, BLOCK, axis=1)[:, :T]) & tok_causal  # (Lq, T)
            ps = true_p * tm[None, None]
            ps = ps / ps.sum(-1, keepdims=True)
            o = ps.reshape(Hkv, g * n_q, T) @ V[0].astype(mx.float32)
            err = mx.linalg.norm(o - true_out, axis=-1) / mx.linalg.norm(true_out, axis=-1)
            if v == "prev":  # first query has no previous step
                omit = 1 - np.mean([len(true_sets[i] & set(S[i])) / TOPK for i in range(1, n_q)])
                mass = (true_bmass[:, 1:] * m[None, 1:]).sum(-1).mean()
                err = err.reshape(Hkv, g, n_q)[..., 1:]
            row[v] = {"omit": float(omit), "mass": float(mass), "out_err": float(err.mean())}
        results.append(row)
        print(
            f"L{li:2d} "
            + " ".join(f"{v}:omit={row[v]['omit']:.3f}/mass={row[v]['mass']:.3f}" for v in ["true", "1-A", "2-M", "2-A", "prev", "rand"]),
            flush=True,
        )
        mx.clear_cache()

    meta = dict(model=model_path, corpus=corpus, n_ctx=n_ctx, n_q=n_q, block=BLOCK, topk=TOPK,
                sink_blocks=SINK_BLOCKS, local_blocks=LOCAL_BLOCKS, n_layers=n_layers)
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    json.dump({"meta": meta, "layers": results}, open(out_path, "w"), indent=1)
    print("wrote", out_path)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--corpus", default="code", choices=["code", "prose"])
    ap.add_argument("--n-ctx", type=int, default=32768)
    ap.add_argument("--n-q", type=int, default=64)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    run(a.model, a.corpus, a.n_ctx, a.n_q, a.seed, a.out)
