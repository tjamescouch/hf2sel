# `hf2sel` → `sel2metal` Benchmark & Honest Architecture Assessment

**Date:** 2026-12-29  
**Hardware:** Apple M3 Ultra (`Mac15,14`, 32 CPU cores, 96 GB unified memory)  
**Precision & Sequence Length:** `float32`, batch `1`, sequence length `L = 64`

This document records an apples-to-apples benchmark of `hf2sel` + `sel2metal` (`main`) against **Apple MLX**, **PyTorch MPS**, and **JAX (`jax.jit`)** on two real transformer architectures ingested from Hugging Face `safetensors`, along with every caveat, benchmark asymmetry, and remaining compiler bottleneck.

---

## 1. Workloads Tested

Both workloads were ingested from `config.json` + `model.safetensors` by `hf2sel` (zero PyTorch) into `(model.sel, tensors.safetensors)`, `mmap`-loaded directly by `sel2metal`, and **all four engines executed the exact same `float32` parameter tensors and token/patch inputs**:

1. **Multimodal SmolVLM / Idefics3 (`20,683,136` params, `53`-line `smolvlm.sel`)**
   - **Vision tower:** 4-layer bidirectional `SigLIP` (`128×128` RGB → `64` `16×16` patches, `DV = 256`, `NHV = 4`, `DHV = 1024`, affine `LayerNorm`, `tanh`-approx `GELU`).
   - **Connector:** Exact Idefics3 `4×4` `pixel_shuffle` (`64 → 4` visual tokens of width `4096`) + bias-free linear projection (`4096 → 384`).
   - **Language decoder:** 6-layer causal `RoPE + GQA + SwiGLU` (`DM = 384`, `NH = 6`, `NKV = 2`, `DH = 1024`, `V = 8,192`, `L = 4` visual + `60` text = `64` tokens).
2. **Real Hugging Face `GPT-2` (`openai-community/gpt2`, `123,702,528` tied params at `L = 64`, `27`-line `gpt2.sel`)**
   - Ingested from local Hugging Face `model.safetensors` shard in **`418.4 ms`** (with tied `Em[50257, 768]` shared across input token lookup and output logits projection, `Conv1D` transpose to `[out, in]`, and `[NH, DK, DM]` head split).
   - 12 causal MHA layers, `DM = 768`, `NH = 12`, `DH = 3072`, `V = 50,257`, HF `gelu_new` tanh-approx `GELU`, `L = 64`.

### Numerical Verification (`||logits||₂` in `float32`)

| Workload | `hf2sel → sel2metal` (`metal-f32`) | Apple MLX `0.30.5` | PyTorch `2.7.1` (`mps`) | JAX `0.12.2` (`jax.jit`) |
| --- | ---: | ---: | ---: | ---: |
| **SmolVLM Multimodal (`20.7M`)** | `287.34436` | `287.34433` | `287.34436` | `287.34433` |
| **Real HF `GPT-2` (`123.7M` tied)** | `127,553.86` | `127,553.91` | `127,553.90` | `127,553.90` |

All four engines agree to `5–7` significant digits in `float32`.

---

## 2. Measured Wall-Clock Results (Apple M3 Ultra)

### A. Steady-State Training Step: Forward + Backward + Adam (`lr = 1e-4`, `float32`)

For `sel2metal`, which runs as a standalone C++ CLI binary (`--data run_in.safetensors`), steady-state GPU step time is measured differentially via `(T(N₂) - T(N₁)) / (N₂ - N₁)` (`N₁ = 8, N₂ = 32` on VLM; `N₁ = 3, N₂ = 11` on GPT-2) so one-time CLI startup and Metal shader compilation cancel out identically to in-memory Python loops. Raw CLI wall times are reported in Table B as well.

| Engine | Backend on M3 Ultra | SmolVLM (`20.7M`) | Real `GPT-2` (`123.7M` tied) | Latency vs. MLX |
| --- | --- | ---: | ---: | --- |
| **Apple MLX `0.30.5`** | Metal GPU (`f32`) | **`16.51 ms/step`** | **`43.41 ms/step`** | **`1.00×` (fastest)** |
| **`hf2sel → sel2metal`** | Metal GPU (`metal-f32`, fused FlashAttn) | **`24.71 ms/step`** | **`72.10 ms/step`** | **`1.50× – 1.66×` (~60–67% of MLX speed)** |
| **PyTorch `2.7.1`** | Apple `mps` GPU (`f32`) | `98.44 ms/step` | `87.93 ms/step` | `sel2metal` is **`1.22× – 3.98×` faster** |
| **JAX `0.12.2`** | XLA 32-core CPU (`f32`)\* | `26.26 ms/step` | `118.40 ms/step` | `sel2metal` is **`1.06× – 1.64×` faster** |

*\*`jax-metal` is unsupported on Python 3.13 + JAX 0.12, forcing JAX onto XLA CPU on Apple Silicon.*

### B. Cold Startup, `mmap` `.safetensors` Load, & Shader Compilation Overhead

| Metric | `hf2sel → sel2metal` (`metal-f32` CLI) | Apple MLX `0.30.5` | PyTorch `2.7.1` (`mps`) | JAX `0.12.2` (`jax.jit`) |
| --- | ---: | ---: | ---: | ---: |
| **HF `safetensors` → `.sel + .safetensors` ingest (`GPT-2`)** | **`418.4 ms`** | — | — | — |
| **Warm in-memory forward pass (`VLM` / `GPT-2`)** | *(N/A via one-shot CLI\*)* | **`3.59 ms` / `6.05 ms`** | `15.20 ms` / `19.10 ms` | `8.55 ms` / `25.26 ms` |
| **One-shot CLI forward (`logits`, incl. `mmap` + compile)** | `5,227.1 ms` / `7,123.8 ms` *(down from `11.60 s` pre-`mmap`)* | — | — | — |
| **Multi-step CLI totals (`VLM` 8 vs 32 / `GPT-2` 3 vs 11)** | `1.30 s` → `1.89 s` / `3.43 s` → `4.01 s` *(down from `6.45 s`)* | — | — | — |

*\*Once resident on WebGPU (as in Hair Trigger's browser engine) or inside a persistent C++ `MetalCompiledGraph`, per-forward dispatch avoids CLI load and shader compilation completely.*

---

## 3. Complete Honesty: Caveats & Where Other Frameworks Had One Hand Tied

1. **PyTorch MPS and MLX were tested on the exact operator graph of `.sel`, not their hand-fused C++ fast paths.**
   - To verify numerical parity against `smolvlm.sel` and `gpt2.sel`, the Python baselines computed attention explicitly (`softmax(Q K^T / sqrt(d) - M) V`) and PyTorch used `torch.einsum` on `[NH, DK, DM]` / `[NKV, NG, DK, DM]` head tensors rather than packed `[3 * DM, DM]` projections + `F.scaled_dot_product_attention` or `mx.fast.scaled_dot_product_attention` + `mx.compile`.
   - Meanwhile, `sel2metal` automatically pattern-matches `E[j ~ %[j; s] (M[i, j] - q . k)] v[j]` in `msl_codegen.cpp` into a single tiled simdgroup **FlashAttention** Metal kernel (collapsing 9 attention ops per layer into 1 kernel without materializing `[B, L, S]` on forward passes). With `F.scaled_dot_product_attention` + packed QKV, PyTorch MPS and `mx.compile` MLX will run faster.
2. **JAX ran on CPU here, not GPU.**
   - Because `jax-metal` lags Python 3.13 / JAX 0.12 on macOS, `sel2metal` beats out-of-the-box JAX on Apple Silicon.
   - On an **NVIDIA A100/H100**, `jax.jit` lowers through XLA + cuBLAS + Triton/cuDNN FlashAttention in `BF16`, where JAX will easily outperform `sel2metal`'s current `float32` CUDA backend.
3. **What we fixed during this benchmark cycle (all shipped on `main`):**
   - **Tied token/LM-head embeddings (`Em`)**: `hf2sel` now detects `tie_word_embeddings` / shared `wte` across all 5 families, cutting `GPT-2` from `162.3M` down to its true `123.7M` (`L=64`) / `124.4M` (`L=1024`) parameter count.
   - **Native `mmap` `.safetensors` + parallel NEON decode in `sel2metal`**: `sel2metal --data` now `mmap`s `.safetensors` (`F32`, `BF16`, `F16`, `F64`, `I32`, `I64`) and `.npz` directly across CPU cores, cutting `GPT-2` multi-step CLI wall time nearly in half (`6.45 s` → `3.43 s`).
   - **Fused FlashAttention in `msl_codegen.cpp`**: Fuses `Permute(K)`, `Q @ K^T`, causal/2D mask, scale, online `simd_max`/`simd_sum` softmax, and `P @ V` into a single threadgroup-tiled Metal kernel across MHA, ViT/SigLIP, and GQA.
   - **Full-batch `>=16.78M`-param teardown guard in `sel2metal`**: Fixed the `offload_host_doubles` teardown crash on full-batch `fit` runs (`48/48` verification suites, `99,347` assertions, `108` `metal-f32` conformance cases passing).

---

## 4. Where `hf2sel` + `sel2metal` Still Loses Today

1. **Cold compilation & AST unrolling (`3.4 s` cached / `14–26 s` cold first compile):**
   - `((attn >> ffn) ** NL)` still unrolls all `NL` transformer blocks in the AST before autodiff and emits one monolithic Metal library compiled by `MTLNewLibraryWithSource`. Folding `** NL` over stacked `[NL, ...]` layer weights via `Scan` will cut cold compile time by `~10×`.
2. **Host `float64` IR staging on CLI launch:**
   - Even with `mmap` `.safetensors` and multi-core NEON decoding, `sel2metal`'s host loader still widens weights into `std::vector<double>` before downcasting to `float32` `MTLBuffer`s on `metal-f32`. Bypassing host `double` staging when `--backend metal-f32` is selected will cut CLI startup from seconds to `< 100 ms`.
3. **No stateful `KV`-cache decode template yet & no `BF16`/`FP16` GPU execution:**
   - Templates currently express full-sequence `[L, DM]` prefill/training in `float32`, leaving `2×` `BF16`/`FP16` memory-bandwidth throughput and `O(L)` KV-cached autoregressive decode as the next compiler milestones.

---

## 5. Where `hf2sel` + `sel2metal` Genuinely Wins

1. **Competitive GPU training speed from 26–53 lines of pure math (`~60–67%` of Apple MLX throughput, zero hand-written backward kernels):**
   - Landing at **`24.7 ms`** vs Apple MLX's **`16.5 ms`** on a multimodal SigLIP + Pixel-Shuffle + RoPE-GQA-SwiGLU VLM—and **`72.1 ms`** vs MLX's **`43.4 ms`** on tied `GPT-2 124M`—purely from automatic symbolic VJP + compiler-emitted FlashAttention & simdgroup GEMM proves the codegen is genuinely fast.
2. **Runs where PyTorch, JAX, and MLX cannot go:**
   - Zero Python, zero PyTorch, zero multi-GB wheel tree: the exact same `.sel` + `.safetensors` lowers to standalone **Metal**, **CUDA**, **C++ CPU**, **browser WebGPU (`WGSL`)**, or **RTL hardware (`sel2rtl`)**.
3. **Radical architectural transparency:**
   - Supported families (`GPT-2`, `Llama/Qwen2/SmolLM`, `Gemma 1`, patch-only ViT/SigLIP VLMs, `SmolVLM/Idefics3`) fit in **26–53 lines** of readable equations—so you can differentiate *through* a pretrained VLM directly inside a physics simulator, game loop, or circuit optimizer.
