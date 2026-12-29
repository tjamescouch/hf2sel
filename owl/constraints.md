# constraints

system-wide dependency, numerical parity, representation, and compiler boundary rules for `hf2sel`.

## stack

- Python `>= 3.10` with `numpy >= 1.24` as the only required runtime dependency
- zero PyTorch, TensorFlow, JAX, or compiled `safetensors` C/Rust extension dependencies in core ingestion
- optional `huggingface_hub >= 0.20` (`[hub]` extra) only for downloading remote Hugging Face Hub repositories
- test-only dependencies: `pytest >= 7.0` and `scipy >= 1.10` (`[test]` extra) for the independent `float64` reference oracle (`tests/reference_hf.py`)
- target execution compiler: `sel2metal` (lowering `.sel` AST-to-AST to C++ `cpu`, Apple Metal `metal-f32`, CUDA, WebGPU WGSL, or `sel2rtl` hardware)

## numerical parity

> Across all five canonical templates (`gpt2`, `llama`/Qwen2, `gemma`, `vlm`, and `smolvlm`), `F32` and `BF16` safetensors inputs, and tied and untied word embeddings, `sel2metal run model.sel logits` must match `tests/reference_hf.py` within `max(|logits - ref|) < 5e-6` on `cpu` (`< 1e-11` for `F32` GPT-2) and `< 5e-5` on `metal-f32`.

## representation

- every canonical `.sel` template stays within 25–55 lines of declarative Selection Calculus with no imperative loops or backend-specific intrinsics
- learnable tensors in emitted `.npz` and `.safetensors` archives carry the `p::<module><0-based-layer>.<param>` prefix
- non-differentiable dimensions (`L`, `DM`, `NH`, `NKV`, `NG`, `DK`, `DH`, `NL`, `V`, `NI`, `NV`, `SF2`, `PD`, `DV`, `NHV`, `DKV`, `DHV`, `NVL`, `DMP`) and norm epsilons (`EPS`, `VEPS`, `LEPS`) are stored as 0-dimensional `float64` scalars
- multi-head and pixel-shuffle projection weights are reshaped and transposed at ingestion time (`[NH, DK, DM]` / `[NH, DM, DK]` for MHA, `[NKV, NG, DK, DM]` / `[NKV, NG, DM, DK]` for GQA, `[SF^2, DM, DV]` for SmolVLM `Wc`) so `.sel` programs remain pure contractions

## performance and compiler boundaries

- ingesting a local 124M-parameter `safetensors` checkpoint (`openai-community/gpt2`) into `model.sel` + `tensors.safetensors` completes in under 1 second on Apple Silicon (`418.4 ms` measured on Apple M3 Ultra)
- steady-state `metal-f32` forward + backward + Adam training steps on `sel2metal` achieve ~60–67% of Apple MLX `f32` throughput (`24.71 ms/step` on 20.7M multimodal SmolVLM, `72.10 ms/step` on 123.7M tied GPT-2 at `L = 64` on M3 Ultra) from pure symbolic autodiff and pattern-matched FlashAttention
- one-shot `sel2metal` CLI launch widens `mmap`-loaded weights through host `float64` staging vectors before uploading `float32` GPU buffers [partial: adds multi-second CLI startup overhead on 20M–124M parameter models]
- `sel2metal` unrolls iterated layer composition `((attn >> ffn) ** NL)` in the AST prior to autodiff and emits a single monolithic Metal shader library [partial: causes `14–26 s` cold first compile and `~3.4 s` cached CLI startup on 12–30 layer transformers until `Scan` over stacked `[NL, ...]` layer weights is implemented]
