# cli-and-api

command-line interface and public python package surface for ingesting local checkpoints or hugging face hub repositories.

## state

- CLI arguments: `source`, `-o` / `--out`, `--seq-len` (default `64` on CLI, `32` in Python `ingest_model`), `--family` (`gpt2`, `llama`, `gemma`, `vlm`, `smolvlm`), and `--format` (`npz`, `safetensors`, `both`)
- frozen `IngestResult(family, sel_path, npz_path, param_count, dims, safetensors_path)` record

## capabilities

- ingest from a local directory containing `config.json` and `*.safetensors`
- download remote checkpoints automatically via `huggingface_hub.snapshot_download` when `source` does not exist on disk and contains `/` (fetching `config.json`, `*.safetensors`, `*.safetensors.index.json`, and `tokenizer.json`)
- emit `model.sel` plus `tensors.npz` (`--format npz`), `tensors.safetensors` (`--format safetensors`), or both (`--format both`) into `<out_dir>`
- emit a formatted JSON summary (`family`, `sel`, `npz`, `safetensors`, `parameters`, `dims`) to standard output when invoked from the CLI
- tokenize prompt strings via `tokenizer.json` or decode/normalize raw image files (`JPEG`/`PNG`) via `preprocessor_config.json` [not-implemented: callers provide `int32` token ID arrays and normalized `(H, W, C)` `float32` image arrays directly]

## interfaces

exposes:
- CLI `hf2sel <source> -o <out_dir> [--seq-len INT] [--family {gpt2,llama,gemma,vlm,smolvlm}] [--format {npz,safetensors,both}]` (also runnable as `python -m hf2sel`)
- Python API `hf2sel.ingest_model(source, out_dir, *, seq_len=32, family=None, dtype=np.float32, emit_safetensors=False, emit_npz=True) -> IngestResult`
- Python helpers `hf2sel.{load_safetensors, build_rope_tables, patchify_image, IngestResult}`

depends on:
- [safetensors-codec](safetensors-codec.md), [architecture-mapper](architecture-mapper.md), and [sel-templates](sel-templates.md)
- optional `huggingface_hub >= 0.20` (`pip install ".[hub]"`) when resolving remote Hugging Face Hub repository IDs

## invariants

- `<out_dir>` is created automatically if it does not exist, and `<out_dir>/model.sel` is always written on successful ingestion
- when `--format safetensors` (`emit_npz=False, emit_safetensors=True`) is requested, `tensors.npz` is not created on disk and `IngestResult.safetensors_path` points to `<out_dir>/tensors.safetensors`
- CLI stdout on exit code `0` is a single valid JSON object whose `parameters` field equals `IngestResult.param_count`
