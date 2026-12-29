# hf2sel

Ingest Hugging Face (`config.json` + `*.safetensors`) LLMs & Visual LLMs into a ~25–53 line
differentiable IR (`model.sel` + `tensors.npz`, [Selection Calculus](https://github.com/tjamescouch/sel)),
lowered AST-to-AST to Metal, CUDA, WebGPU, CPU, or RTL hardware — zero PyTorch required.

Give `hf2sel` an open-weights LLM or Visual LLM directory (or HuggingFace Hub repo ID) and it
emits two files ready for `sel2metal` on Metal, CUDA, WebGPU, or CPU:

1. **`model.sel`** — the complete architecture in 25–53 lines of Selection Calculus (with automatic tied `Em` token/LM-head embeddings when `tie_word_embeddings` is enabled).
2. **`tensors.npz` or `tensors.safetensors`** (`--format safetensors`) — all weights (`p::...`, including `BF16` / `F16` / `F32` safetensors shards),
   RoPE tables, pixel-shuffle selectors, and dimensions, `mmap`-loaded directly by `sel2metal`.

```sh
pip install -e ".[hub]"
python3 -m hf2sel HuggingFaceTB/SmolVLM-256M-Instruct -o ./smolvlm_sel --seq-len 128 --format safetensors
sel2metal run ./smolvlm_sel/model.sel logits --data ./smolvlm_sel/tensors.safetensors --backend metal-f32 --out ./logits.npz
```

## Canonical `.sel` Model Library

| Template | Lines | Families Covered | Primitives |
| --- | --- | --- | --- |
| `hf2sel/templates/gpt2.sel` | 27 | GPT-2 (`Conv1D` & `Linear`) | Learned `PosEnc`, affine `LayerNorm`, causal `MHA`, exact `erf` `GELU` |
| `hf2sel/templates/llama.sel` | 26 | Llama 2/3, Mistral, SmolLM2, Qwen2 / Qwen2.5 | `RMSNorm`, half-split `RoPE`, `GQA` (`NH / NKV`), optional QKV bias, `SwiGLU` |
| `hf2sel/templates/gemma.sel` | 26 | Gemma 1 / Gemma 2 | $\sqrt{d_m}$ embed scale, $(1 + w)$ `RMSNorm`, `RoPE`, `GQA`, `GeGLU` |
| `hf2sel/templates/vlm.sel` | 50 | LLaVA / PaliGemma Visual LLMs | Bidirectional `ViT/SigLIP` patch tower + 2-layer `GELU` connector + causal `RoPE-GQA-SwiGLU` decoder |
| `hf2sel/templates/smolvlm.sel` | 53 | **SmolVLM-256M / 500M / 2.2B** (`Idefics3`, Apache-2.0) | `SigLIP` `tanh`-`GELU` tower + `4x4` `pixel_shuffle` (`1024 -> 64` visual tokens) + no-bias linear connector + `RoPE-GQA-SwiGLU` decoder |

## Quickstart: Ingesting & Running `SmolVLM-256M-Instruct` (Apache-2.0)

`HuggingFaceTB/SmolVLM-256M-Instruct` (`apache-2.0`, built on `SmolLM2-135M-Instruct` + `siglip-base-patch16-512`)
encodes a `512x512` RGB frame into `32 x 32 = 1024` patches (`16x16`), folds each `4x4` spatial block via
`pixel_shuffle(scale_factor=4)` into **64 visual tokens**, projects `12288 -> 576`, and runs 30 GQA-SwiGLU layers (`NH=9, NKV=3, DK=64`):

```python
import subprocess
import numpy as np
from hf2sel import ingest_model, patchify_image

# 1. Download (or point at a local checkout) and emit smolvlm_sel/{model.sel, tensors.npz}
res = ingest_model("HuggingFaceTB/SmolVLM-256M-Instruct", "./smolvlm_sel", seq_len=64)
print(res.family, res.param_count, res.dims)  # smolvlm, ~256M params, NV=64 visual tokens

# 2. Patchify a normalized (512, 512, 3) float32 RGB frame into (1024, 768) patches
rgb = np.zeros((512, 512, 3), dtype=np.float32)
patches = patchify_image(rgb, patch_size=16)

# 3. Pack 64 leading image-slot placeholders + 64 text token IDs (total L = 128)
text_ids = np.ones((64,), dtype=np.int32)
full_toks = np.concatenate([np.zeros((res.dims["NV"],), dtype=np.int32), text_ids])

with np.load(res.npz_path, allow_pickle=False) as z:
    payload = {k: z[k] for k in z.files}
payload["Patches"] = patches
payload["Toks"] = full_toks
np.savez("./smolvlm_sel/run_in.npz", **payload)

# 4. Run inference (or `fit` backpropagation) directly on sel2metal (metal-f32, cuda-tc, or cpu)
subprocess.run(
    ["sel2metal", "run", str(res.sel_path), "logits", "--data", "./smolvlm_sel/run_in.npz", "--backend", "metal-f32", "--out", "./smolvlm_sel/logits.npz"],
    check=True,
)
```

## Verification

`tests/test_hf2sel.py` builds `F32` and `BF16` safetensors fixtures across all five templates
(`gpt2`, `llama` GQA, `qwen2` biased GQA + tied embeddings, `gemma`, LLaVA `vlm`, and
`smolvlm` `Idefics3` pixel-shuffle with 2D RGB images), executes the emitted `model.sel` + `tensors.npz`
through `sel2metal` on both `cpu` (`float64`) and `metal-f32` (Apple GPU), and verifies every
logit tensor against an independent reference (`tests/reference_hf.py`) to `< 5e-6` on CPU and `< 5e-5` on GPU.

## Benchmarks & Honest Tradeoffs

See [`docs/BENCHMARK.md`](docs/BENCHMARK.md) for measured M3 Ultra wall-clock benchmarks (`hf2sel → sel2metal` vs. Apple MLX, PyTorch MPS, and `jax.jit`), methodology caveats, and current compiler bottlenecks.
