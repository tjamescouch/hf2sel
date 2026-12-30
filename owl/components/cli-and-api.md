# cli-and-api

command-line driver and public python API for ingesting local checkpoints or hugging face hub repositories into `model.sel` and tensor archives.

## state

- CLI options: `source`, `-o` / `--out`, `--seq-len` (`64` CLI default, `32` `ingest_model` default), `--family` (`gpt2`, `llama`, `gemma`, `vlm`, `smolvlm`), and `--format` (`npz`, `safetensors`, `both`)
- frozen `IngestResult(family, sel_path, npz_path, param_count, dims, safetensors_path)` record

## capabilities

- ingest from a local directory holding `config.json` and `*.safetensors`
- download remote Hugging Face Hub checkpoints automatically via `huggingface_hub.snapshot_download` when `source` is not a local path and contains `/`
- write `model.sel` plus `tensors.npz` (`--format npz`), `tensors.safetensors` (`--format safetensors`), or both (`--format both`) into `<out_dir>`
- print a single valid JSON summary (`family`, `sel`, `npz`, `safetensors`, `parameters`, `dims`) to stdout on CLI completion
- export trained or WebGPU-fine-tuned `.sel` `p::*` archives back into drop-in Hugging Face directories (`hf2sel export <sel_dir_or_archive> -o <hf_dir> [--dtype {f32,bf16,f16}] [--push-to-hub REPO_ID]`, Python `hf2sel.export_model(...)`, and a zero-dependency browser ES module `exportSafetensorsBundle(...)` for in-browser checkpoint download from `bigbabytalk` and `hair-trigger`) [not-implemented: `hf2sel export` CLI subcommand, `export_model` Python API, and browser ES-module `.safetensors` exporter]
- tokenize raw text strings via `tokenizer.json` or decode/resize raw `JPEG`/`PNG` files via `preprocessor_config.json` [not-implemented: callers supply `int32` token ID vectors and normalized `(H, W, C)` `float32` image arrays]

## interfaces

exposes:
- CLI: `hf2sel <source> -o <out_dir> [--seq-len INT] [--family {gpt2,llama,gemma,vlm,smolvlm}] [--format {npz,safetensors,both}]` (`python -m hf2sel`)
- Python: `hf2sel.ingest_model(source, out_dir, *, seq_len=32, family=None, dtype=np.float32, emit_safetensors=False, emit_npz=True) -> IngestResult`
- helpers: `hf2sel.{load_safetensors, build_rope_tables, patchify_image, IngestResult}`

depends on:
- [safetensors-codec](safetensors-codec.md), [architecture-mapper](architecture-mapper.md), and [sel-templates](sel-templates.md)
- optional `huggingface_hub >= 0.20` (`[hub]`) for remote repository IDs

## invariants

- `<out_dir>` is created automatically on valid inputs and always contains `<out_dir>/model.sel` on exit `0`
- `--format safetensors` omits `tensors.npz` on disk and sets `IngestResult.safetensors_path` to `<out_dir>/tensors.safetensors`
- CLI stdout on exit `0` parses as JSON with `parameters == IngestResult.param_count`
