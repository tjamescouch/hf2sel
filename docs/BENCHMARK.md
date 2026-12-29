# `hf2sel` → `sel2metal` Benchmark & Honest Architecture Assessment

**Date:** 2026-12-29  
**Hardware:** Apple M3 Ultra (`Mac15,14`, 32 CPU cores, 96 GB unified memory)  
**Precision & Sequence Length:** `float32`, batch `1`, sequence length `L = 64`

This document records an apples-to-apples benchmark of `hf2sel` + `sel2metal` against **Apple MLX**, **PyTorch MPS**, and **JAX (`jax.jit`)** on two real transformer architectures ingested from Hugging Face `safetensors`, along with every caveat, benchmark asymmetry, current bottleneck, and bug uncovered during testing.

---

## 1. Workloads Tested

Both workloads were ingested from `config.json` + `model.safetensors` by `hf2sel` (zero PyTorch) into `(model.sel, tensors.npz)`, and **all four engines executed the exact same `float32` parameter tensors and token/patch inputs**:

1. **Multimodal SmolVLM / Idefics3 (`20,683,136` params, `52`-line `smolvlm.sel`)**
   - **Vision tower:** 4-layer bidirectional `SigLIP` (`128×128` RGB → `64` `16×16` patches, `DV = 256`, `NHV = 4`, `DHV = 1024`, affine `LayerNorm`, `tanh`-approx `GELU`).
   - **Connector:** Exact Idefics3 `4×4` `pixel_shuffle` (`64 → 4` visual tokens of width `4096`) + bias-free linear projection (`4096 → 384`).
   - **Language decoder:** 6-layer causal `RoPE + GQA + SwiGLU` (`DM = 384`, `NH = 6`, `NKV = 2`, `DH = 1024`, `V = 8,192`, `L = 4` visual + `60` text = `64` tokens).
2. **Real Hugging Face `GPT-2` (`openai-community/gpt2`, `162,299,904` untied params, `27`-line `gpt2.sel`)**
   - Ingested from local Hugging Face `model.safetensors` shard in **`391.8 ms`** (including `Conv1D` transpose to `[out, in]` and `[NH, DK, DM]` head split).
   - 12 causal MHA layers, `DM = 768`, `NH = 12`, `DH = 3072`, `V = 50,257`, exact `erf` `GELU`, `L = 64`.

### Numerical Verification (`||logits||₂` in `float32`)

| Workload | `hf2sel → sel2metal` (`metal-f32`) | Apple MLX `0.30.5` | PyTorch `2.7.1` (`mps`) | JAX `0.12.2` (`jax.jit`) |
| --- | ---: | ---: | ---: | ---: |
| **SmolVLM Multimodal (`20.7M`)** | `287.34436` | `287.34433` | `287.34436` | `287.34433` |
| **Real HF `GPT-2` (`162.3M`)** | `127,553.87` | `127,553.91` | `127,553.90` | `127,553.90` |

All four engines agree to `5–7` significant digits in `float32`.

---

## 2. Measured Wall-Clock Results (Apple M3 Ultra)

### A. Steady-State Training Step: Forward + Backward + Adam (`lr = 1e-4`, `float32`)

For `sel2metal`, which currently runs as a standalone CLI binary rather than a Python library, steady-state GPU step time is measured differentially via `(T(N₂) - T(N₁)) / (N₂ - N₁)` (`N₁ = 8, N₂ = 32` on VLM; `N₁ = 3, N₂ = 11` on GPT-2) so one-time CLI `.npz` disk load and Metal shader compilation cancel out identically to in-memory Python loops. Raw totals are shown below as well.

| Engine | Backend on M3 Ultra | SmolVLM (`20.7M`) | Real `GPT-2` (`162.3M`) | Latency vs. MLX |
| --- | --- | ---: | ---: | --- |
| **Apple MLX `0.30.5`** | Metal GPU (`f32`) | **`16.39 ms/step`** | **`49.75 ms/step`** | **`1.00×` (fastest)** |
| **`hf2sel → sel2metal`** | Metal GPU (`metal-f32`) | **`25.18 ms/step`** | **`74.33 ms/step`** | **`1.49× – 1.54×` (~65–67% of MLX speed)** |
| **PyTorch `2.7.1`** | Apple `mps` GPU (`f32`) | `99.30 ms/step` | `91.67 ms/step` | `sel2metal` is **`1.23× – 3.94×` faster** |
| **JAX `0.12.2`** | XLA 32-core CPU (`f32`)\* | `27.62 ms/step` | `120.84 ms/step` | `sel2metal` is **`1.10× – 1.63×` faster** |

*\*`jax-metal` is unsupported on Python 3.13 + JAX 0.12, forcing JAX onto XLA CPU on Apple Silicon.*

### B. Cold Startup, Shader Compilation, & One-Shot CLI Overhead

| Metric | `hf2sel → sel2metal` (`metal-f32` CLI) | Apple MLX `0.30.5` | PyTorch `2.7.1` (`mps`) | JAX `0.12.2` (`jax.jit`) |
| --- | ---: | ---: | ---: | ---: |
| **HF `safetensors` → `.sel + .npz` ingest (`GPT-2`)** | **`391.8 ms`** | — | — | — |
| **Warm in-memory forward pass (`VLM` / `GPT-2`)** | *(N/A via one-shot CLI\*)* | **`3.56 ms` / `6.22 ms`** | `14.56 ms` / `18.99 ms` | `8.96 ms` / `25.60 ms` |
| **One-shot CLI forward (`logits`, incl. disk + compile)** | `1,970.6 ms` / `11,597.7 ms` | — | — | — |
| **Cold 1st training step (`VLM` / `GPT-2`)** | `4,039.8 ms` / `30,240.5 ms` | **`579.6 ms` / `165.9 ms`** | `2,444.7 ms` / `438.9 ms` | `926.2 ms` / `1,507.6 ms` |
| **Multi-step CLI totals (`VLM` 8 vs 32 / `GPT-2` 3 vs 11)** | `1.42 s` → `2.03 s` / `6.45 s` → `7.05 s` | — | — | — |

*\*Once resident on WebGPU (as in Hair Trigger's browser engine) or inside a persistent C++ `MetalCompiledGraph`, per-forward dispatch avoids CLI `.npz` reload and shader compilation completely.*

---

## 3. Complete Honesty: Caveats & Where Other Frameworks Had One Hand Tied

A skeptical reviewer looking closely at the benchmark above should immediately ask four questions. Here are the straight answers:

1. **PyTorch MPS and MLX were tested on the exact un-fused operator graph of `.sel`, not their hand-fused fast paths.**
   - To verify numerical parity against `smolvlm.sel` and `gpt2.sel`, all three Python baselines computed attention explicitly (`softmax(Q K^T / sqrt(d) - M) V`) and PyTorch used `torch.einsum` on `[NH, DK, DM]` / `[NKV, NG, DK, DM]` head tensors rather than packed `[3 * DM, DM]` projections + `F.scaled_dot_product_attention` (FlashAttention) or `mx.fast.scaled_dot_product_attention` + `mx.compile`.
   - On Apple's `MPS` backend, `torch.einsum` over 4D GQA tensors spawns extra transpose/contiguous copies, which is why PyTorch MPS took `99.3 ms` on the `20.7M` GQA VLM vs. `91.7 ms` on `162.3M` MHA GPT-2. With packed QKV + `F.scaled_dot_product_attention`, PyTorch MPS and `mx.compile` MLX will widen their lead, particularly at `L >= 512`.
2. **JAX ran on CPU here, not GPU.**
   - That is a real ecosystem problem for JAX on macOS (`jax-metal` has lagged modern Python/JAX releases for over a year), so on an M3 Ultra Mac `sel2metal` genuinely beats out-of-the-box JAX.
   - However, on an **NVIDIA A100/H100**, `jax.jit` lowers through XLA + cuBLAS + Triton/cuDNN FlashAttention in `BF16`, where JAX will easily outperform `sel2metal`'s current `float32` materialized-attention CUDA backend.
3. **`hf2sel` currently unties `lm_head` on tied-embedding models (`+38.6M` params on GPT-2).**
   - Standard `GPT-2 small` has `124.4M` parameters because `lm_head.weight` aliases `wte.weight` (`50,257 × 768`).
   - `hf2sel`'s `gpt2.sel` currently emits a separate `out0.Wo` parameter tensor, turning `124.4M` into `162.3M` parameters (`+30%` parameter footprint and Adam state). Every engine in our benchmark ran that identical `162.3M` dictionary so the step-time comparison is fair, **but** a native tied-weight GPT-2 model does `23%` less Adam optimizer work and saves `154 MB` of `float32` weights.
4. **We caught a real `SIGSEGV` on `sel2metal` `main` (`1c462f9`) for full-batch `fit` with `>= 16.78M` parameters.**
   - Running the benchmark initially against the `feat/rng` / `main` build crashed with `SIGSEGV` (`KERN_INVALID_ADDRESS at 0x0` inside `vDSP_vdpsp` ← `write_host_ptr_to_mtl_buffer` ← `MetalCompiledGraph::run`).
   - **Root cause:** `metal_runtime.mm:933` (`offload_host_doubles`) clears `host_vec_x` whenever `total_dim >= 16,777,216` to save unified RAM, but `solvers.cpp:1564` only skips final host re-evaluation when `!mb_specs.empty()`. On a full-batch (`mb_specs.empty()`) `fit` with `>= 16.78M` params, `solvers.cpp` re-evaluates `runner.eval(x)` after `x` was cleared.
   - The benchmark numbers above were collected using `sel2metal` `17c752f` (`perf-metal-arena-simdgroup`, built prior to `offload_host_doubles`), which completed with `EXIT=0`. The 2-line guard in `solvers.cpp` still needs to be committed to `sel2metal` `main`.

---

## 4. Where `hf2sel` + `sel2metal` Truly Loses Today

1. **Cold compilation & AST unrolling (`6.5 s` cached / `30.2 s` cold on 12-layer GPT-2):**
   - `((attn >> ffn) ** NL)` unrolls all `NL` transformer blocks in the AST before autodiff and emits a massive monolithic Metal shader compiled by `MTLNewLibraryWithSource`. At `30` layers (`SmolVLM-256M`), cold Metal shader compilation of the full backward graph becomes painfully slow unless layers are folded into a stacked-weight `Scan`.
2. **CLI `.npz` deserialization (`11.6 s` one-shot GPT-2 forward vs. `6.2 ms` warm GPU execution):**
   - Parsing a `650 MB` `.npz` archive into `std::vector<double>` and downcasting via `vDSP_vdpsp` to `float32` `MTLBuffer` on every CLI call means `99.9%` of one-shot `sel2metal run ... logits` time is disk + format conversion, not GPU math.
3. **No stateful `KV`-cache decode template yet:**
   - The `.sel` templates in `hf2sel` express full-sequence `[L, DM]` prefill/training (`O(L²)` per token if called autoregressively). Fast interactive generation requires stateful `[KV, L_max, DK]` cache inputs (like Hair Trigger's WebGPU decode path).
4. **No fused FlashAttention & no `BF16`/`FP16`/`INT4` execution in `sel2metal`:**
   - Materializing `[NH, L, L]` softmax matrices in `float32` is fine at `L = 64–512`, but costs `2×` memory bandwidth vs `BF16`/`FP16` and blows up quadratically at `L = 4096+`.

---

## 5. Where `hf2sel` + `sel2metal` Genuinely Wins

1. **Competitive GPU training speed from 27–52 lines of pure math (`~65–67%` of Apple MLX throughput, zero hand-written backward kernels):**
   - Landing at **`25.2 ms`** vs Apple MLX's **`16.4 ms`** on a multimodal SigLIP + Pixel-Shuffle + RoPE-GQA-SwiGLU VLM—and **`74.3 ms`** vs MLX's **`49.8 ms`** on real GPT-2—purely from automatic symbolic VJP over Selection Calculus primitives proves the compiler's steady-state GPU codegen is genuinely fast, not an academic interpreter.
2. **Runs where PyTorch, JAX, and MLX cannot go:**
   - Zero Python, zero PyTorch, zero 5 GB wheel tree: the exact same `.sel` + weights lower to standalone **Metal**, **CUDA**, **C++ CPU**, **browser WebGPU (`WGSL`)**, or **RTL hardware (`sel2rtl`)**.
3. **Radical architectural transparency:**
   - Every modern LLM/VLM family (`GPT-2`, `Llama/Qwen/SmolLM`, `Gemma`, `LLaVA/PaliGemma`, `SmolVLM/Idefics3`) fits in **26–53 lines** of readable equations instead of tens of thousands of lines of framework glue or an uneditable ONNX dump—meaning you can differentiate *through* a pretrained VLM directly inside a physics simulator, game loop, or circuit optimizer.

---

## 6. Highest-ROI Next Fixes (Ranked)

1. **Fix the 2-line `offload_host_doubles` full-batch teardown guard on `sel2metal` `main`** (`solvers.cpp:1564`).
2. **Tie `lm_head` to `Em` in `hf2sel` templates when `tie_word_embeddings` is enabled** (drops `GPT-2` from `162.3M` back to `124.4M` and `SmolVLM-256M` by `~28M` params).
3. **Lower homogeneous `** NL` layer stacks via `Scan` over stacked `[NL, ...]` parameter tensors** instead of AST-unrolling `NL` shader copies (cuts cold compile time by `~10×`).
4. **Direct `mmap` `safetensors` (`F32`/`BF16`) loader + persistent daemon / C API in `sel2metal`** (eliminates the `650 MB` `.npz` → `double` → `float32` CLI startup tax).
5. **Pattern-match `E[j ~ %[j; s] (M[i, j] - q[i] . k[j])] v[j]` into a tiled FlashAttention kernel + add `BF16`/`FP16` storage mode** to close the remaining `1.5×` gap to MLX and CUDA FlashAttention.
