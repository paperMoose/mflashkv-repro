# mflashkv-repro

A small test of one claim in MiniMax's [MFlashKV paper](https://github.com/MiniMax-AI/MFlashKV/blob/main/docs/MFlashKV-MiniMax.pdf) (Observation 3 / Fig 5, read with Tables 4 and 5): if you pick a layer's KV blocks early, using a hidden state from an earlier layer and no retraining, too many blocks get missed and retrieval gets worse.

Runs on Apple Silicon with MLX. Tested on an M3 Max (128 GB) with Qwen2.5-7B-Instruct, Llama-3.1-8B-Instruct and Qwen3-8B, all bf16.

Results and caveats are in [FINDINGS.md](FINDINGS.md).

## Files

- `lookahead.py`: block-selection overlap at 32K tokens (the Fig 5a analog). Measures omission, attention mass captured and attention-output error for each selection variant.
- `needle.py`: multi-key needle retrieval with sparse decoding (the Fig 5b analog). `--topks` sweeps the block budget. `--picker-kv N` scores blocks with only KV head N's query group.
- `summarize.py`: prints tables from `lookahead.py` JSON.
- `run_model.sh <hf-id> <name>`: runs both lookahead corpora and the needle sweep for one model.
- `runs/`: every JSON and log from the runs reported here, including two superseded partial needle logs (see FINDINGS).

## Run

```bash
uv sync
./run_model.sh mlx-community/Qwen2.5-7B-Instruct-bf16 qwen25_7b
uv run python needle.py --model mlx-community/Qwen2.5-7B-Instruct-bf16 \
  --topks 128,32 --picker-kv 0 --no-dense --out runs/needle_qwen25_7b_picker_kv1.json
uv run python summarize.py runs/lookahead_qwen25_7b_code.json

# 128K (Llama only, prose; ~5.5 h on an M3 Max)
M=mlx-community/Meta-Llama-3.1-8B-Instruct-bf16
uv run python lookahead.py --model $M --corpus prose --n-ctx 131072 --out runs/lookahead_llama31_8b_prose_128k.json
uv run python needle.py --model $M --n-ctx 128000 --topks 512,128,32 --out runs/needle_llama31_8b_128k.json
```

`data/mobydick.txt` is Project Gutenberg #2701. The code corpus is Python's stdlib `asyncio/` package, read from the local interpreter.
