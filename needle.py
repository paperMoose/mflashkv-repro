"""Does training-free lookahead hurt retrieval? (MFlashKV paper, Fig 5b analog.)

RULER-style multi-key needle task: several "special magic number for <key>" lines are
hidden in ~32K tokens of prose; the question asks for one key. Only the haystack is
prefilled densely; the question, chat suffix and answer are decoded token by token,
block-sparse in layers >= 2: each step attends to the sink block, the local tail, and
the Top-k 16-token blocks chosen by one of:

  dense : no sparsity (full attention)
  true  : layer l's own query (layer-local oracle selection)
  1-A / 2-M / 2-A : layer l's indexer fed an earlier residual (see lookahead.py)

Layers 0 and 1 stay dense (the paper has them index from their own inputs instead).
"""

import argparse
import json
import os
import random
import re
import time

import mlx.core as mx
import numpy as np
from mlx_lm import load
from mlx_lm.models.cache import make_prompt_cache

BLOCK = 16
SINK_BLOCKS = 1
LOCAL_BLOCKS = 4
MODES = ["dense", "true", "1-A", "2-M", "2-A"]
WORDS = ("amber basil cobalt dune ember fjord garnet harbor indigo juniper kestrel lagoon "
         "meadow nimbus onyx prairie quartz raven saffron tundra umber violet willow zephyr").split()


def build_prompt(tok, hay_ids, n_ctx, n_keys, rng):
    keys = rng.sample(WORDS, n_keys)
    vals = [str(rng.randint(1_000_000, 9_999_999)) for _ in keys]
    needles = [f"One of the special magic numbers for {k} is: {v}." for k, v in zip(keys, vals)]
    target = rng.randrange(n_keys)
    question = (f"What is the special magic number for {keys[target]} mentioned in the provided text? "
                f"Answer with just the number.")
    head = "Some special magic numbers are hidden within the following text. Make sure to memorize them.\n\n"
    msgs = [{"role": "user", "content": head + "@@HAY@@" + "\n\n" + question}]
    tmpl = tok.apply_chat_template(msgs, add_generation_prompt=True, tokenize=False, enable_thinking=False)
    pre, post = tmpl.split("@@HAY@@")
    pre_ids, post_ids = tok.encode(pre), tok.encode(post, add_special_tokens=False)
    needle_ids = [tok.encode(" " + n + " ", add_special_tokens=False) for n in needles]
    budget = n_ctx - len(pre_ids) - len(post_ids) - sum(map(len, needle_ids))
    start = rng.randrange(0, len(hay_ids) - budget)
    hay = hay_ids[start : start + budget]
    # Insert needles at random depths (10%-90%).
    depths = sorted(rng.uniform(0.1, 0.9) for _ in needles)
    ids, last = list(pre_ids), 0
    for d, nid in zip(depths, needle_ids):
        cut = int(d * len(hay))
        ids += hay[last:cut] + nid
        last = cut
    ids += hay[last:] + post_ids
    return ids, vals[target], len(post_ids)


def layer_qkv(attn, xn, offset):
    B, L, _ = xn.shape
    q = attn.q_proj(xn).reshape(B, L, attn.n_heads, -1)
    k = attn.k_proj(xn).reshape(B, L, attn.n_kv_heads, -1)
    v = attn.v_proj(xn).reshape(B, L, attn.n_kv_heads, -1)
    if hasattr(attn, "q_norm"):
        q, k = attn.q_norm(q), attn.k_norm(k)
    q, k, v = (t.transpose(0, 2, 1, 3) for t in (q, k, v))
    return attn.rope(q, offset=offset), attn.rope(k, offset=offset), v


def sel_query(layer, resid, offset):
    attn = layer.self_attn
    q = attn.q_proj(layer.input_layernorm(resid)).reshape(1, 1, attn.n_heads, -1)
    if hasattr(attn, "q_norm"):
        q = attn.q_norm(q)
    return attn.rope(q.transpose(0, 2, 1, 3), offset=offset)


def decode_step(model, cache, token, mode, topk, picker_kv=None):
    inner = model.model
    h = inner.embed_tokens(mx.array([[token]]))
    pre_attn, pre_mlp = [], []
    for li, (layer, c) in enumerate(zip(inner.layers, cache)):
        attn = layer.self_attn
        pre_attn.append(h)
        off = c.offset
        q, k, v = layer_qkv(attn, layer.input_layernorm(h), off)
        K, V = c.update_and_fetch(k, v)
        T = K.shape[2]
        Hkv, D = K.shape[1], K.shape[3]
        g = attn.n_heads // Hkv
        qf = q.reshape(Hkv, g, D).astype(mx.float32)
        Kf = K[0].astype(mx.float32)
        s = (qf @ Kf.transpose(0, 2, 1)) * attn.scale  # (Hkv, g, T)
        if mode != "dense" and li >= 2:
            src = {"true": None, "1-A": pre_attn[li - 1] if li >= 1 else None,
                   "2-M": pre_mlp[li - 2], "2-A": pre_attn[li - 2]}[mode]
            qs = qf if src is None else sel_query(layer, src, off).reshape(Hkv, g, D).astype(mx.float32)
            ss = s if src is None else (qs @ Kf.transpose(0, 2, 1)) * attn.scale
            if picker_kv is not None:  # small picker: one key head and its query heads
                ss = ss[picker_kv : picker_kv + 1]
            nb = (T + BLOCK - 1) // BLOCK
            pad = nb * BLOCK - T
            if pad:
                ss = mx.pad(ss, [(0, 0), (0, 0), (0, pad)], constant_values=-mx.inf)
            bs = ss.reshape(ss.shape[0], g, nb, BLOCK).max(axis=(0, 1, 3))  # (nb,)
            cur = (T - 1) // BLOCK
            blk = mx.arange(nb)
            cand = (blk >= SINK_BLOCKS) & (blk <= cur - LOCAL_BLOCKS)
            bs = mx.where(cand, bs, -mx.inf)
            chosen = mx.argpartition(-bs, topk)[:topk]
            keep = (~cand) | (mx.zeros((nb,), dtype=mx.int32).at[chosen].add(1) > 0)
            tmask = mx.repeat(keep, BLOCK)[:T]
            s = mx.where(tmask[None, None], s, -mx.inf)
        p = mx.softmax(s, axis=-1)
        o = (p @ V[0].astype(mx.float32)).reshape(1, 1, attn.n_heads * D).astype(h.dtype)
        h = h + attn.o_proj(o)
        pre_mlp.append(h)
        h = h + layer.mlp(layer.post_attention_layernorm(h))
    logits = model.lm_head(inner.norm(h)) if hasattr(model, "lm_head") else inner.embed_tokens.as_linear(inner.norm(h))
    return int(mx.argmax(logits[0, -1]).item())


def run(model_path, n_ctx, n_samples, n_keys, topks, max_new, seed, out_path, picker_kv=None, dense=True):
    modes = ([("dense", 0)] if dense else []) + [(m, k) for k in topks for m in MODES[1:]]
    names = [m if m == "dense" else f"{m}@{k}" for m, k in modes]
    model, tok = load(model_path)
    hay = open("data/mobydick.txt").read()
    hay = hay[hay.find("CHAPTER 1. Loomings"):]
    hay_ids = tok.encode(hay, add_special_tokens=False)
    rng = random.Random(seed)
    eos = set(tok.eos_token_ids) if hasattr(tok, "eos_token_ids") else {tok.eos_token_id}
    rows = []
    for i in range(n_samples):
        ids, gold, n_tail = build_prompt(tok, hay_ids, n_ctx, n_keys, rng)
        cache = make_prompt_cache(model)
        t0 = time.time()
        # Dense prefill covers only the haystack. The question and chat suffix go through
        # the same (sparse) decode path as the answer, so retrieval depends on selection.
        prompt, tail = ids[:-n_tail], ids[-n_tail:]
        for s in range(0, len(prompt), 2048):
            model(mx.array(prompt[s : s + 2048])[None], cache=cache)
            mx.eval([c.state for c in cache])
        base = cache[0].offset
        row = {"i": i, "gold": gold, "n_tokens": len(ids)}
        for (mode, topk), name in zip(modes, names):
            for t in tail[:-1]:
                decode_step(model, cache, t, mode, topk, picker_kv)
            out, t = [], tail[-1]
            for _ in range(max_new):
                t = decode_step(model, cache, t, mode, topk, picker_kv)
                if t in eos:
                    break
                out.append(t)
            for c in cache:
                c.trim(c.offset - base)
            text = tok.decode(out)
            row[name] = {"text": text, "ok": gold in re.sub(r"[,\s]", "", text)}
        rows.append(row)
        print(f"[{i}] {time.time()-t0:.0f}s gold={gold} " + " ".join(f"{m}={'Y' if row[m]['ok'] else 'n'}" for m in names), flush=True)
    acc = {m: float(np.mean([r[m]["ok"] for r in rows])) for m in names}
    print("accuracy", json.dumps(acc))
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    meta = dict(model=model_path, n_ctx=n_ctx, n_samples=n_samples, n_keys=n_keys, topks=topks, block=BLOCK,
                sink_blocks=SINK_BLOCKS, local_blocks=LOCAL_BLOCKS, seed=seed, picker_kv=picker_kv)
    json.dump({"meta": meta, "accuracy": acc, "rows": rows}, open(out_path, "w"), indent=1)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--n-ctx", type=int, default=32000)
    ap.add_argument("--n-samples", type=int, default=20)
    ap.add_argument("--n-keys", type=int, default=8)
    ap.add_argument("--topks", default="128,32,8", help="comma-separated block budgets")
    ap.add_argument("--max-new", type=int, default=16)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--picker-kv", type=int, default=None,
                    help="score blocks with only this KV head's group (emulates a small indexer)")
    ap.add_argument("--no-dense", action="store_true")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    run(a.model, a.n_ctx, a.n_samples, a.n_keys, [int(k) for k in a.topks.split(",")], a.max_new, a.seed, a.out, a.picker_kv, not a.no_dense)
