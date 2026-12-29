# model-ingestion

converts a local checkpoint folder or hugging face hub repository ID into a runnable `model.sel` and companion tensor archive.

## flow

1. caller invokes [cli-and-api](../components/cli-and-api.md) (`hf2sel` or `ingest_model`) with `source`, `out_dir`, `seq_len`, optional `family`, and output archive format.
2. when `source` is absent on disk and contains `/`, `ingest_model` fetches `config.json`, `*.safetensors`, `*.safetensors.index.json`, and `tokenizer.json` from Hugging Face Hub.
3. `ingest_model` parses `config.json` and resolves the architecture family via `--family` or [architecture-mapper](../components/architecture-mapper.md) `detect_family`.
4. [safetensors-codec](../components/safetensors-codec.md) decodes single or sharded `*.safetensors` weights into NumPy arrays.
5. [architecture-mapper](../components/architecture-mapper.md) checks divisibility invariants, reshapes weights into `p::*` bindings, detects tied embeddings, and builds RoPE (`Cos`, `Sin`, `Rot`) and multimodal (`Ps`, `Iv`, `It`) tables for `seq_len`.
6. [sel-templates](../components/sel-templates.md) renders `<out_dir>/model.sel` in tied `Em` or untied `Wo` form.
7. [safetensors-codec](../components/safetensors-codec.md) writes `tensors.npz`, `tensors.safetensors`, or both, and `ingest_model` returns `IngestResult`.

## failure modes

- local `source` missing (and lacking `/`) or missing `config.json`: raises `FileNotFoundError` before creating `<out_dir>`.
- remote Hub ID requested without `huggingface_hub` installed: raises `ModuleNotFoundError`.
- directory contains zero `*.safetensors` files: raises `FileNotFoundError`.
- corrupt `.safetensors` header or unsupported quantized dtype: raises `ValueError`.
- unsupported `model_type` without a compatible `--family`, missing required checkpoint tensor (`KeyError`), or invalid head/sequence/patch dimensions (`ValueError`): aborts before writing archives.
