# model-ingestion

converts a local checkpoint directory or hugging face hub repository ID into a runnable `model.sel` and tensor archive directory.

## flow

1. caller invokes [cli-and-api](../components/cli-and-api.md) (`hf2sel` CLI or `ingest_model`) with `source`, `out_dir`, `seq_len`, optional `family`, and archive format selection.
2. if `source` is not an existing local path and contains `/`, `ingest_model` downloads `config.json`, `*.safetensors`, `*.safetensors.index.json`, and `tokenizer.json` from Hugging Face Hub into the local Hub snapshot cache.
3. `ingest_model` reads `<source>/config.json` and resolves the model family via explicit override or [architecture-mapper](../components/architecture-mapper.md) `detect_family`.
4. [safetensors-codec](../components/safetensors-codec.md) loads single or sharded `*.safetensors` weights from `<source>` into NumPy arrays.
5. [architecture-mapper](../components/architecture-mapper.md) validates dimensions, reshapes/transposes weights into `p::*` layout, detects tied embeddings, and constructs RoPE (`Cos`, `Sin`, `Rot`) and multimodal (`Ps`, `Iv`, `It`) tables for the requested `seq_len`.
6. [sel-templates](../components/sel-templates.md) renders the family `.sel` template (in tied `Em` or untied `Wo` form) to `<out_dir>/model.sel`.
7. [safetensors-codec](../components/safetensors-codec.md) writes `<out_dir>/tensors.npz`, `<out_dir>/tensors.safetensors`, or both according to the selected format.
8. `ingest_model` sums `p::*` element counts into `param_count` and returns `IngestResult` (which the CLI serializes as JSON to stdout).

## failure modes

- `source` does not exist locally and either lacks `/` or `config.json` is absent: raises `FileNotFoundError` before creating `<out_dir>`.
- `source` is a remote Hub repo ID and `huggingface_hub` is not installed: raises `ModuleNotFoundError`.
- `<source>` contains no `*.safetensors` files: raises `FileNotFoundError`.
- `.safetensors` shard has a truncated/corrupt header or an unsupported tensor dtype (such as quantized `I8` or `F8_E4M3`): raises `ValueError`.
- `config.json` describes an unsupported architecture (such as MoE, Mamba, or an unknown `model_type`) without a compatible `--family`: raises `ValueError`.
- a required tensor name is missing from the checkpoint shards: raises `KeyError` listing every candidate tensor key attempted.
- `seq_len` exceeds GPT-2 `max_position_embeddings`, `NH` is not divisible by `NKV`, RoPE `DK` is odd, or SmolVLM patch grid is not divisible by `scale_factor`: raises `ValueError`.
