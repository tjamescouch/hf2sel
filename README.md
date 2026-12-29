# hf2sel

HuggingFace (`config.json` + `*.safetensors`) to pure [Selection Calculus](https://github.com/tjamescouch/sel)
(`model.sel` + `tensors.npz`) — zero PyTorch required.

Give `hf2sel` an open-weights LLM or Visual LLM directory (or HuggingFace Hub repo ID) and it
emits two files ready for `sel2metal` on Metal, CUDA, WebGPU, or CPU:

1. **`model.sel`** — the complete architecture in 20–43 lines of Selection Calculus.
2. **`tensors.npz`** — all weights (`p::...`, including `BF16` / `F16` / `F32` safetensors shards),
   RoPE tables, and dimensions.

```sh
python3 -m hf2sel /path/to/hf-model -o ./out --seq-len 128
sel2metal run ./out/model.sel logits --data ./out/tensors.npz --backend metal-f32 --out ./logits.npz
```

## Canonical `.sel` Model Library

| Template | Lines | Families Covered | Primitives |
| --- | --- | --- | --- |
| `hf2sel/templates/gpt2.sel` | 25 | GPT-2 (`Conv1D` & `Linear`) | Learned `PosEnc`, affine `LayerNorm`, causal `MHA`, exact `erf` `GELU` |
| `hf2sel/templates/llama.sel` | 25 | Llama 2/3, Mistral, SmolLM, Qwen2 / Qwen2.5 | `RMSNorm`, half-split `RoPE`, `GQA` (`NH / NKV`), optional QKV bias, `SwiGLU` |
| `hf2sel/templates/gemma.sel` | 25 | Gemma 1 / Gemma 2 | $\sqrt{d_m}$ embed scale, $(1 + w)$ `RMSNorm`, `RoPE`, `GQA`, `GeGLU` |
| `hf2sel/templates/vlm.sel` | 43 | LLaVA / SigLIP / PaliGemma / SmolVLM Visual LLMs | Bidirectional `ViT/SigLIP` patch tower + 2-layer `GELU` connector + causal `RoPE-GQA-SwiGLU` decoder |

## Feeding Raw Camera Frames to a Visual LLM (`vlm.sel`)

```python
import numpy as np
from hf2sel import ingest_model, patchify_image

res = ingest_model("/path/to/vlm-checkpoint", "./vlm_sel", seq_len=64)
patches = patchify_image(rgb_frame_hwc_float32, patch_size=14)  # (NI, 3 * 14 * 14)
```

## Verification

`tests/test_hf2sel.py` builds `F32` and `BF16` safetensors fixtures across all four families
(`gpt2`, `llama` GQA, `qwen2` biased GQA + tied embeddings, `gemma`, and multimodal `vlm`
with raw 2D RGB images), runs `hf2sel`, executes the emitted `model.sel` + `tensors.npz`
through `sel2metal` on both `cpu` (`float64`) and `metal-f32` (Apple GPU), and checks every
logit tensor against an independent NumPy/SciPy reference implementation (`reference_hf.py`)
to `< 1e-11` on CPU and `< 1e-4` on GPU.
