# hf2sel

Ingest Hugging Face (`config.json` + `*.safetensors`) LLMs & Visual LLMs into a **26–53 line** differentiable [Selection Calculus (`.sel`)](https://github.com/tjamescouch/sel) program + flat tensor archive — lowered AST-to-AST by [`sel2metal`](https://github.com/tjamescouch/sel2metal) to **Metal, CUDA, WebGPU, CPU, or RTL hardware** with **zero PyTorch**.

```mermaid
flowchart LR
    HF["Hugging Face Checkpoint<br/>config.json + *.safetensors<br/>(F32 / F16 / BF16 shards)"]
    ING["hf2sel<br/>Zero-PyTorch Ingester<br/>Tied Em · RoPE · Pixel-Shuffle"]
    IR["Portable Differentiable IR<br/>26–53 line model.sel<br/>+ tensors.safetensors / .npz"]
    COMP["sel2metal<br/>Tensor SSA + Symbolic VJP<br/>+ Fused FlashAttention"]
    MTL["Apple Metal<br/>metal-f32 / df64"]
    CUDA["NVIDIA CUDA<br/>f64 / f32 / cuda-tc"]
    WEB["WebGPU & CPU<br/>WGSL · Accelerate · OpenBLAS"]
    RTL["Silicon RTL<br/>sel2rtl Verilog-2005"]

    HF --> ING --> IR --> COMP
    COMP --> MTL
    COMP --> CUDA
    COMP --> WEB
    IR -.-> RTL
```

---

## Quickstart

```sh
pip install -e ".[hub]"
python3 -m hf2sel HuggingFaceTB/SmolVLM-256M-Instruct -o ./smolvlm_sel --seq-len 128 --format safetensors
sel2metal run ./smolvlm_sel/model.sel logits --data ./smolvlm_sel/tensors.safetensors --backend metal-f32 --out ./logits.npz
```

---

## Canonical `.sel` Model Library

| Template | Lines | Families Covered | Primitives |
| :--- | ---: | :--- | :--- |
| `hf2sel/templates/gpt2.sel` | 27 | GPT-2 (`Conv1D` & `Linear`) | Learned `PosEnc`, affine `LayerNorm`, causal `MHA`, HF `gelu_new` tanh-`GELU` (exact `erf` if `activation_function=gelu`), tied `Em` |
| `hf2sel/templates/llama.sel` | 26 | Llama 2/3, Mistral, SmolLM2, Qwen2 / Qwen2.5 | `RMSNorm`, half-split `RoPE` with `llama3` scaling, optional sliding window, `GQA` (`NH / NKV`), optional QKV bias, `SwiGLU` |
| `hf2sel/templates/gemma.sel` | 26 | Gemma 1 | $\sqrt{d_m}$ embed scale, $(1 + w)$ `RMSNorm`, `RoPE`, `GQA`, tanh-approx `GeGLU` |
| `hf2sel/templates/vlm.sel` | 50 | Patch-only ViT/SigLIP + Llama VLMs | Bidirectional patch tower + 2-layer `GELU` connector + causal `RoPE-GQA-SwiGLU`. Stock LLaVA (CLIP `[CLS]` / `quick_gelu` / `vision_feature_layer=-2`) and PaliGemma are rejected. |
| `hf2sel/templates/smolvlm.sel` | 53 | **SmolVLM-256M / 500M / 2.2B** (`Idefics3`, Apache-2.0) | `SigLIP` `tanh`-`GELU` tower + `4×4` `pixel_shuffle` (`1024 → 64`) + linear connector + `RoPE-GQA-SwiGLU` |

---

## Apple M3 Ultra Benchmarks (Forward + Backward + Adam, `float32`, `L = 64`)

Measured on identical `float32` tensors ingested from `safetensors` (`||logits||₂` verified across all four engines to 5–7 digits):

| Engine | Backend (M3 Ultra) | SmolVLM (`20.7M`, `52`-line `.sel`) | Real HF `GPT-2` (`123.7M` tied, `27`-line `.sel`) | Relative Speed |
| :--- | :--- | ---: | ---: | :--- |
| **Apple MLX `0.30.5`** | Metal GPU (`f32`) | **`16.51 ms/step`** | **`43.41 ms/step`** | `1.00×` baseline |
| **`hf2sel → sel2metal`** | Metal GPU (`metal-f32`, fused FlashAttn) | **`24.71 ms/step`** | **`72.10 ms/step`** | **`~60–67%` of MLX** (zero Python) |
| **PyTorch `2.7.1`** | Apple `mps` GPU (`f32`) | `98.44 ms/step` | `87.93 ms/step` | `sel2metal` is **`1.22×–3.98×` faster** |
| **JAX `0.12.2`** | XLA 32-core CPU (`f32`)\* | `26.26 ms/step` | `118.40 ms/step` | `sel2metal` is **`1.06×–1.64×` faster** |

*\*`jax-metal` is unsupported on Python 3.13 + JAX 0.12; PyTorch/MLX baselines ran explicit attention to match `.sel` op-for-op. Full cold-start overhead, `mmap` timings, caveats, and remaining compiler bottlenecks are documented honestly in **[`docs/BENCHMARK.md`](docs/BENCHMARK.md)**.*

---

## Python API: Multimodal `SmolVLM-256M-Instruct`

```python
import subprocess, numpy as np
from hf2sel import ingest_model, patchify_image

res = ingest_model("HuggingFaceTB/SmolVLM-256M-Instruct", "./smolvlm_sel", seq_len=64)
patches = patchify_image(np.zeros((512, 512, 3), dtype=np.float32), patch_size=16)  # (1024, 768)
full_toks = np.concatenate([np.zeros((res.dims["NV"],), dtype=np.int32), np.ones((64,), dtype=np.int32)])

with np.load(res.npz_path, allow_pickle=False) as z:
    payload = {k: z[k] for k in z.files}
payload.update({"Patches": patches, "Toks": full_toks})
np.savez("./smolvlm_sel/run_in.npz", **payload)

subprocess.run(["sel2metal", "run", str(res.sel_path), "logits", "--data", "./smolvlm_sel/run_in.npz",
                "--backend", "metal-f32", "--out", "./smolvlm_sel/logits.npz"], check=True)
```

---

## Verification, Specification & License

- **Differential Parity (`tests/test_hf2sel.py`, `tests/test_regressions.py`)**: Synthesizes `F32` and `BF16` `safetensors` fixtures across the supported families (`gpt2`, `llama`, `qwen2`, `gemma`, patch-only `vlm`, `smolvlm`), executes `model.sel` + `tensors.npz` through `sel2metal` (`cpu` `float64` & `metal-f32`), and checks every logit tensor against `tests/reference_hf.py` (`< 5e-6` CPU, `< 5e-5` GPU). Training `fit` is next-token cross-entropy. Unsupported families (`gemma2`, `qwen3`, `paligemma`, `qwen2_vl`, CLIP-style LLaVA) raise `ValueError`.
- **[`owl/product.md`](owl/product.md)** — declarative OWL system specification.
- **[`docs/BENCHMARK.md`](docs/BENCHMARK.md)** — full M3 Ultra benchmark numbers, methodology caveats, and compiler roadmap.
- **License**: [MIT](LICENSE).
