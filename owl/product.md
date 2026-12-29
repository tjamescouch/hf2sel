# hf2sel

ingests hugging face transformer and vision-language checkpoints into standalone selection calculus (`.sel`) programs and flat tensor archives.

## components

- [safetensors-codec](components/safetensors-codec.md) - reads and writes single or sharded `.safetensors` and `.npz` weight archives without pytorch
- [architecture-mapper](components/architecture-mapper.md) - detects model families and maps checkpoint weights, rope tables, and multimodal selectors into `.sel` bindings
- [sel-templates](components/sel-templates.md) - canonical differentiable `.sel` programs for supported language and vision-language families
- [cli-and-api](components/cli-and-api.md) - command-line entrypoint and python functions for local or hugging face hub ingestion

## behaviors

- [model-ingestion](behaviors/model-ingestion.md) - end-to-end conversion from a checkpoint source to `model.sel` and tensor archives
- [multimodal-execution-and-parity](behaviors/multimodal-execution-and-parity.md) - patchifying images, running `sel2metal`, and verifying differential logit parity

## constraints

see [constraints.md](constraints.md)
