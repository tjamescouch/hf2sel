# multimodal-execution-and-parity

prepares runtime token and image patch inputs, executes `model.sel` on `sel2metal`, and verifies differential numerical parity against an independent reference oracle.

## flow

1. caller ingests a model via [model-ingestion](model-ingestion.md) at text length `seq_len` (`L` for text decoders, `NT` for Visual LLMs).
2. for Visual LLMs (`vlm` or `smolvlm`), caller passes a normalized `(H, W, C)` `float32` RGB frame to `patchify_image(rgb, patch_size)` to produce `Patches[NI, C * P * P]`, and prepends `NI` (`vlm`) or `NV = NI / SF^2` (`smolvlm`) leading zero placeholder IDs to `NT` text token IDs to form `Toks[L]`.
3. for text-only decoders (`gpt2`, `llama`, `gemma`), caller supplies `int32` token IDs `Toks[L]` directly.
4. caller writes the updated `Toks` (and `Patches` for VLMs) into the runtime `.npz` or `.safetensors` data archive.
5. caller invokes `sel2metal run model.sel logits --data <archive> --backend <backend> --out logits.npz` for forward evaluation (or targets `fit` to run symbolic reverse-mode autodiff and optimizer steps).
6. in differential verification (`pytest`), `tests/test_hf2sel.py` builds `F32` and `BF16` `.safetensors` checkpoints across all five templates (both tied and untied embeddings), runs `sel2metal` on `cpu` (`float64`) and `metal-f32` (Apple GPU), and compares output `logits` elementwise against `tests/reference_hf.py` (`float64` NumPy/SciPy reference with explicit 2D strided patch convolution and `Idefics3Connector.pixel_shuffle`).

## failure modes

- image array passed to `patchify_image` is not 3-dimensional `(H, W, C)` or `H`/`W` is not divisible by `patch_size`: raises `ValueError`.
- runtime `Toks` length does not equal ingested `L` (including leading `NI` or `NV` visual slots on VLMs) or `Patches` shape does not equal `(NI, PD)`: `sel2metal` fails with a non-zero exit code on tensor shape mismatch.
- `sel2metal` binary is missing or shader compilation fails: subprocess exits non-zero and test assertion reports `sel2metal` stderr/stdout.
- max absolute difference `max(|logits - ref|)` exceeds the backend parity threshold in [constraints.md](../constraints.md): differential verification fails.
