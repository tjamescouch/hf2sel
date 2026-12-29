# hf2sel

ingests hugging face transformer and vision-language checkpoints into standalone selection calculus (`.sel`) programs and flat `.safetensors` or `.npz` tensor archives with zero pytorch.

## components

- [safetensors-codec](components/safetensors-codec.md) - reads single or sharded `.safetensors` checkpoints and writes `.npz` or `mmap`-ready `.safetensors` archives
- [architecture-mapper](components/architecture-mapper.md) - detects model families and maps weights, rope tables, and multimodal selectors into `.sel` bindings
- [sel-templates](components/sel-templates.md) - 26–53 line differentiable `.sel` templates for supported language and vision-language families
- [cli-and-api](components/cli-and-api.md) - command-line driver and python api for local directory or hugging face hub ingestion

## behaviors

- [model-ingestion](behaviors/model-ingestion.md) - end-to-end conversion from a checkpoint source to `model.sel` and tensor archives
- [multimodal-execution-and-parity](behaviors/multimodal-execution-and-parity.md) - patchifying images, executing on `sel2metal`, and verifying differential logit parity

## constraints

see [constraints.md](constraints.md)
