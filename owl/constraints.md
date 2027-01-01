# constraints

stack, differential parity, representation, and compiler boundary rules for `hf2sel`.

## stack

- Python `>= 3.10` with `numpy >= 1.24` as the sole required runtime dependency
- zero PyTorch, TensorFlow, JAX, or compiled `safetensors` C/Rust extensions in core ingestion
- optional `huggingface_hub >= 0.20` (`[hub]` extra) for downloading remote Hugging Face Hub repositories
- test-only `pytest >= 7.0` and `scipy >= 1.10` (`[test]` extra) for the independent `float64` NumPy/SciPy reference oracle (`tests/reference_hf.py`)
- downstream execution compiler: `sel2metal` (lowering `.sel` AST-to-AST to CPU `float64`, Apple Metal `metal-f32`, NVIDIA CUDA, WebGPU WGSL, or `sel2rtl` hardware)

## numerical parity

> Across all five canonical templates (`gpt2`, `llama`/Qwen2, `gemma`, `vlm`, and `smolvlm`), `F32` and `BF16` safetensors inputs, and tied and untied word embeddings, `sel2metal run model.sel logits` must match `tests/reference_hf.py` within `max(|logits - ref|) < 5e-6` on `cpu` (`< 1e-11` for `F32` GPT-2) and `< 5e-5` on `metal-f32`.

## representation

- keep every canonical `.sel` template within 25–55 lines of pure declarative Selection Calculus with zero target-specific intrinsics
- prefix every learnable tensor key in emitted `.npz` and `.safetensors` archives with `p::<module><0-based-layer>.<param>`
- encode non-differentiable dimensions and norm epsilons (`L`, `DM`, `NH`, `NKV`, `NG`, `DK`, `DH`, `NL`, `V`, `WIN`, `NI`, `NV`, `SF2`, `PD`, `DV`, `NHV`, `DKV`, `DHV`, `NVL`, `DMP`, `EPS`, `VEPS`, `LEPS`) as 0-dimensional `float64` scalars
- reshape and transpose multi-head and pixel-shuffle projection weights at ingestion time (`[NH, DK, DM]` / `[NH, DM, DK]` for MHA, `[NKV, NG, DK, DM]` / `[NKV, NG, DM, DK]` for GQA, `[SF^2, DM, DV]` for SmolVLM `Wc`) so `.sel` templates stay pure tensor contractions

## performance and compiler boundaries

- ingest a local 124M-parameter `safetensors` checkpoint (`openai-community/gpt2`) into `model.sel` + `tensors.safetensors` in `< 1 s` on Apple Silicon (`418.4 ms` measured on M3 Ultra)
- sustain `~60–67%` of Apple MLX `f32` forward + backward + Adam throughput on `sel2metal` `metal-f32` (`24.71 ms/step` on 20.7M SmolVLM, `72.10 ms/step` on 123.7M tied GPT-2 at `L = 64` on M3 Ultra)
- one-shot `sel2metal` CLI launch stages `mmap`-read weights through host `float64` buffers before uploading `float32` GPU tensors [partial: adds multi-second one-shot CLI startup latency on 20M–124M models]
- `sel2metal` unrolls `((attn >> ffn) ** NL)` prior to autodiff and emits one monolithic Metal shader library [partial: causes `14–26 s` cold first compile and `~3.4 s` cached CLI compile latency on 12–30 layer transformers until `Scan` over stacked `[NL, ...]` layer weights is lowered]
