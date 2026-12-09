# Findings

## The claim being tested

MFlashKV streams KV blocks from SSD. Before it can compute layer ℓ's attention, it has to know which blocks layer ℓ will need, so the fetch can start early. The paper scores blocks for layer ℓ using the hidden state from layer ℓ−2 ("2-M": the pre-MLP residual two layers back). Section 3, Observation 3 and Fig 5 argue that doing this without training does not work well enough:

- Omission (blocks the true selection would pick that lookahead misses): median 12.4% / 16.0% / 18.0% for 1-A / 2-M / 2-A, with worst layers at 47–54%.
- RULER-32K multikey accuracy: 81.8 with true selection, 74.8 / 70.2 / 70.0 with training-free lookahead.

Read that next to Tables 4 and 5, which fill in the rest of the picture:

- The Fig 5 / Table 4 numbers come from an "unadapted early 32K pre-training checkpoint". That's why the baseline is only 81.8%.
- On later long-context checkpoints (Table 5), switching on 2-M lookahead without retraining ("Initial") moved RULER MK from 100.0 to 100.0 at 32K, and from 98.0 to 97.6 at 128K. Continued training recovered it to 99.8.
- The large training-free loss comes from combining lookahead with 4x index compression: 81.8 → 32.8 on the early checkpoint. That combination, plus the compression itself, is what motivates staged continued training.

So the paper's own position is roughly this: lookahead alone costs a little on a mature model and more on an immature one, and stacking it with compression costs a lot. This repo checks the training-free lookahead part on small open models. (An earlier draft of this file compared against Fig 5 alone and claimed the paper's conclusion did not reproduce. That was a misreading; this version corrects it.)

## Setup

- Models: Qwen2.5-7B-Instruct, Llama-3.1-8B-Instruct, Qwen3-8B, all bf16, run in MLX on an M3 Max.
- Context: 32K tokens (plus one 128K run on Llama, Result 4). Blocks of 16 tokens, top-128 blocks, plus one pinned sink block and 4 local tail blocks (the paper's settings).
- Block score: max over heads and tokens of q·k, using all of the layer's attention heads as the picker. None of these models has a dedicated indexer.
- Lookahead query: layer ℓ's own `input_layernorm` + `q_proj` (+ `q_norm` on Qwen3) + RoPE, applied to an earlier residual. Keys are layer ℓ's real cached keys.
  - `true`: the layer's own input (oracle)
  - `1-A`: layer ℓ−1's pre-attention residual
  - `2-M`: layer ℓ−2's pre-MLP residual (the paper's choice)
  - `2-A`: layer ℓ−2's pre-attention residual
  - `prev`: the previous decode step's true selection
  - `rand`: random blocks
- Layers 0–1 always run dense.
- Sanity check: recomputed true attention matches the model's attention output (relative error < 0.05) at every layer.

## Result 1: lookahead misses about as many blocks as the paper says

`lookahead.py`, 64 query positions at the end of a 32K context. Omission is relative to the true top-128. Output error is the relative L2 error of the sparse attention output vs full attention, so `true` has nonzero error as well.

| Model / corpus | 2-M omission median | 2-M worst layer | 2-A worst layer | out_err true | out_err 2-M | out_err rand |
|---|---|---|---|---|---|---|
| Paper (MiniMax-M4) | 16.0% | 47–54% (range across variants) | | | | |
| Qwen2.5-7B / code | 25.4% | 40.4% | 53.9% | .115 | .114 | .428 |
| Qwen2.5-7B / prose | 28.1% | 51.4% | 56.0% | .196 | .196 | .421 |
| Llama-3.1-8B / code | 22.6% | 54.7% | 80.3% | .128 | .131 | .394 |
| Llama-3.1-8B / prose | 25.3% | 60.3% | 79.3% | .154 | .161 | .390 |
| Qwen3-8B / code | 28.3% | 66.9% | 89.6% | .129 | .133 | .816 |
| Qwen3-8B / prose | 32.5% | 71.7% | 87.5% | .215 | .222 | .806 |

Full tables, including 1-A and prev: `uv run python summarize.py runs/lookahead_*.json`.

The omission side of the paper's measurement reproduces. Open models miss 1.4–2x more blocks than MiniMax-M4 does, and their worst layers miss as much as the paper's or more. The ordering 1-A < 2-M < 2-A < prev also matches.

But the missed blocks carry almost no attention. With 2-M, attention mass captured drops by only 0.1–0.3 points, and output error stays within 0.7 points of the oracle. Random selection, by contrast, quadruples the error. Most of what lookahead misses are near-ties at the edge of the top 128.

## Result 2: at 32K and the paper's budget, retrieval doesn't care

`needle.py`: 8 key/number pairs hidden in ~32K tokens of Moby Dick at random depths of 10–90%, with one key asked about. The haystack is prefilled densely. The question, the chat suffix and the answer are all decoded with sparse attention. 20 samples per model, scored as % correct.

| Budget | Method | Qwen2.5-7B | Llama-3.1-8B | Qwen3-8B |
|---|---|---|---|---|
| | dense | 100 | 100 | 100 |
| 128 | true | 100 | 100 | 95 |
| 128 | 1-A | 100 | 100 | 100 |
| 128 | 2-M | 100 | 100 | 100 |
| 128 | 2-A | 100 | 100 | 95 |
| 32 | true | 100 | 100 | 95 |
| 32 | 2-M | 100 | 100 | 95 |
| 32 | 2-A | 100 | 100 | 90 |
| 8 | true | 95 | 95 | 90 |
| 8 | 1-A | 85 | 95 | 70 |
| 8 | 2-M | 70 | 100 | 85 |
| 8 | 2-A | 75 | 95 | 60 |

At 128 blocks, no model shows any lookahead penalty. A penalty shows up only at 8 blocks, and only on the two Qwen models. Llama passes even at 8 blocks, so this task is too easy for Llama to separate the methods. Its rows are uninformative rather than evidence that lookahead is safe.

## Result 3: a small picker hurts, but not because of lookahead

A real indexer is much smaller than a model's full set of attention heads. The paper's has 16 index heads sharing one key head. To get closer to that, `--picker-kv 0` scores blocks using only the query heads in KV head 0's group (7 heads on Qwen2.5, 4 on Llama and Qwen3). Attention itself still uses all heads.

| Budget | Method | Qwen2.5-7B | Llama-3.1-8B | Qwen3-8B |
|---|---|---|---|---|
| 128 | true | 80 | 100 | 80 |
| 128 | 1-A | 85 | 100 | 90 |
| 128 | 2-M | 85 | 100 | 85 |
| 128 | 2-A | 95 | 100 | 90 |
| 32 | true | 40 | 100 | 75 |
| 32 | 1-A | 30 | 95 | 75 |
| 32 | 2-M | 30 | 100 | 75 |
| 32 | 2-A | 45 | 95 | 50 |

(Files are named `*_picker_kv1.json`, meaning one KV head, index 0.)

A small picker costs accuracy even when it uses the correct query: true@128 falls to 80% on both Qwen models. Lookahead on top of that costs nothing at 128 blocks. The lookahead rows are equal to or above `true`, which is within noise for n=20. At 32 blocks, 2-M again matches `true`, and only 2-A on Qwen3 falls clearly below it.

## Result 4: at 128K, the cost of lookahead grows as the budget shrinks

Llama-3.1-8B (natively 128K), full-head picker, prose only.

**Block selection, 131,072 tokens, top-128** (`runs/lookahead_llama31_8b_prose_128k.json`):

| Variant | Omission median | Worst layer | Mass vs true | out_err median |
|---|---|---|---|---|
| true | 0 | 0 | | .267 |
| 1-A | 25.9% | 81.2% | −1.0 pt | .289 |
| 2-M | 33.1% | 94.9% | −1.8 pt | .314 |
| 2-A | 32.3% | 90.9% | −1.7 pt | .301 |
| prev | 42.1% | 63.9% | −1.3 pt | .283 |
| rand | 98.4% | 98.7% | −30.2 pt | .749 |

Compared with 32K on the same model and corpus, the 2-M output-error gap over `true` grows from +0.7 to +4.7 points, and the captured-mass gap grows from −0.2 to −1.8 points. At 128K, 2-M is also worse than simply reusing the previous step's selection (`prev`), which was not true at 32K.

**Needle retrieval, ~128K tokens, 20 samples** (`runs/needle_llama31_8b_128k.json`), in % correct:

| Budget (share of history) | true | 1-A | 2-M | 2-A |
|---|---|---|---|---|
| dense | 100 | | | |
| 512 (6.4%, the share 128 blocks covers at 32K) | 95 | 100 | 95 | 90 |
| 128 (1.6%, the paper's budget) | 90 | 85 | 85 | 75 |
| 32 (0.4%) | **75** | **40** | **40** | **30** |

At 32K, Llama passed every method at every budget down to 8 blocks. At 128K:

- At 512 blocks there is no lookahead penalty.
- At the paper's 128-block budget, 2-M is one sample behind `true`. That's within noise, and consistent with the paper's mature-checkpoint result (98.0 → 97.6 at 128K).
- At 32 blocks, lookahead loses 35–45 points against `true` (75% vs 30–40%). That gap is well outside n=20 noise.

## What this means

1. **The paper's omission numbers are real and general.** Training-free lookahead misses a fifth to a third of the true top-128 blocks on three open model families at 32K, and a third at 128K. Some layers miss almost everything.
2. **At the paper's budget, lookahead alone costs little.** At 32K the missed blocks are low-mass near-ties, and needle accuracy matches `true` on all three models. At 128K, 2-M trails `true` by one sample. This agrees with the paper's own mature-checkpoint result (Table 5), not with Fig 5's early checkpoint.
3. **The cost of lookahead scales with how tight the budget is relative to the history.** At a fixed 128K context, the gap goes from none (512 blocks) to small (128) to large (32). At 32K, a gap appears only at 8 blocks, and only on the Qwen models.
4. **Picker quality matters at least as much as timing.** Shrinking the picker to one KV group hurt even with the correct query. That's consistent with the paper's finding that index compression, not lookahead, causes most of the training-free loss.

What this repo adds to the paper: lookahead's cost is not a fixed property. It depends on the slack in the budget. Systems that serve long contexts with a fixed top-k move toward the regime where training-free lookahead breaks, which supports adapting the model rather than relying on corrective reads alone.

What it can't separate: whether MiniMax-M4's early-checkpoint drop at 32K (Fig 5) comes from model immaturity, from the compact trained indexer, from sparse training, or from RULER being harder than this needle test.

## Caveats

- **Small n.** 20 needle samples per cell, so ±~20pp at 95% confidence near 80%. Differences of one or two samples mean nothing.
- **Emulated pickers.** The open models have no indexer, so "full heads" and "one KV group" stand in for one. Neither is the paper's trained FP4 indexer.
- **Different models.** 7–8B dense models trained with dense attention, vs the paper's trillion-parameter sparse-attention MoE.
- **128K for one model only.** Llama-3.1-8B on prose. The code corpus has only 105K tokens, and the Qwen models are natively 32K.
- **Homemade task**, not RULER.
- **Not end to end.** There is no SSD, no cache, and no timing measurement. This tests selection quality only.
- **The needle design changed twice after seeing results.** Both changes are disclosed here, and the superseded logs are kept in `runs/`:
  1. The first version prefilled the question densely, with 4 keys. Every mode scored 10/10 (`needle_qwen25_7b_densequestion_partial.log`). A dense question can attend to the needle directly, so sparse selection was never really tested. The fix was to prefill only the haystack, decode the question sparsely, and use 8 keys.
  2. A k=128-only run (`needle_qwen25_7b_k128_partial.log`, 4/4 everywhere) showed a ceiling, so a budget sweep (128/32/8) was added.

  The small-picker test was added after the main results to address the obvious objection that full heads make the picker unrealistically forgiving.
- **Decode check.** fp32 manual decode vs the model's own bf16 forward pass, teacher-forced: 20/20 top-1 agreement, max probability difference 0.029.
