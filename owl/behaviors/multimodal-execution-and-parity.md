# multimodal-execution-and-parity

prepares token and image patch inputs, runs `model.sel` through `sel2metal`, and checks differential logit parity against an independent float64 reference.

## flow

1. caller ingests a checkpoint via [model-ingestion](model-ingestion.md) at text length `seq_len` (`L` for text decoders, `NT` for VLMs).
2. on VLMs (`vlm` or `smolvlm`), caller converts a normalized `(H, W, C)` `float32` RGB frame via `patchify_image(rgb, patch_size)` into `Patches[NI, C * P * P]` and prepends `NI` (`vlm`) or `NV = NI / SF^2` (`smolvlm`) zero placeholder IDs to `NT` text token IDs to form `Toks[L]`.
3. on text decoders (`gpt2`, `llama`, `gemma`), caller supplies `int32` token IDs `Toks[L]` directly.
4. caller writes `Toks` (and `Patches` on VLMs) into the `.npz` or `.safetensors` archive and runs `sel2metal run model.sel logits --data <archive> --backend <backend> --out logits.npz` (or targets `fit` for reverse-mode AD + optimizer steps).
5. in automated verification (`pytest`), `tests/test_hf2sel.py` synthesizes `F32` and `BF16` checkpoints across all five families (tied and untied), runs `sel2metal` on `cpu` (`float64`) and `metal-f32`, and checks elementwise `logits` against `tests/reference_hf.py` within the tolerances in [constraints.md](../constraints.md).
6. on bidirectional round-trip verification (`hf -> sel -> hf` via [checkpoint-export](checkpoint-export.md)), exporter converts `p::*` weights back into a Hugging Face directory and confirms `0`-ulp tensor equality on unmodified `F32`/`BF16` checkpoints and `< 1e-5` forward logit parity after fine-tuning updates [not-implemented: bidirectional round-trip `hf -> sel -> hf` parity suite].

## failure modes

- image passed to `patchify_image` is not 3D `(H, W, C)` or `H`/`W` is not divisible by `patch_size`: raises `ValueError`.
- `Toks` length `!= L` or `Patches` shape `!= (NI, PD)`: `sel2metal` exits non-zero on shape mismatch.
- `sel2metal` binary unavailable or shader build fails: subprocess exits non-zero and surfaces stderr.
- `max(|logits - ref|)` exceeds `< 5e-6` on `cpu` (`< 1e-11` on `F32` GPT-2) or `< 5e-5` on `metal-f32`: differential parity test fails.
