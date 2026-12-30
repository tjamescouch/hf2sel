# hf2sel

bidirectional codec between hugging face transformer and vision-language checkpoints and standalone selection calculus (`.sel`) programs with flat `.safetensors` or `.npz` tensor archives and zero pytorch.

## components

- [safetensors-codec](components/safetensors-codec.md) - reads and writes single or sharded `.safetensors` checkpoints, `.npz` archives, and browser-downloadable `model.safetensors` bundles
- [architecture-mapper](components/architecture-mapper.md) - maps weights, rope tables, and multimodal selectors bidirectionally between hugging face schemas (`config.json`) and `.sel` `p::*` bindings
- [sel-templates](components/sel-templates.md) - 26–53 line differentiable `.sel` templates for supported language and vision-language families
- [cli-and-api](components/cli-and-api.md) - command-line driver, python api, and browser ES-module serializer for both `hf -> sel` ingestion and `sel -> hf` checkpoint export

## behaviors

- [model-ingestion](behaviors/model-ingestion.md) - forward conversion from a hugging face checkpoint source to `model.sel` and tensor archives
- [checkpoint-export](behaviors/checkpoint-export.md) - reverse export from `.sel` trained or fine-tuned `p::*` weights back to a standard hugging face directory (`model.safetensors`, `config.json`, tokenizer, and model card)
- [multimodal-execution-and-parity](behaviors/multimodal-execution-and-parity.md) - patchifying images, executing on `sel2metal`, and verifying forward and round-trip (`hf -> sel -> hf`) logit parity

## constraints

see [constraints.md](constraints.md)
