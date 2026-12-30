# checkpoint-export

reverses `hf -> sel` ingestion (and exports native `.sel`-trained models such as `babytalk` and `bigbabytalk`) from `p::*` tensor archives back into standard Hugging Face Hub checkpoint directories loadable by `transformers`, `vLLM`, `MLX`, and `llama.cpp` [not-implemented: bidirectional `sel -> hf` export codec (`export_model` / `hf2sel export`) and zero-backend browser `.safetensors` exporter].

## flow

1. caller invokes [cli-and-api](../components/cli-and-api.md) (`hf2sel export` or `export_model`, or the zero-backend browser ES module exporter) with a `.sel` model directory or `(model.sel, tensors.npz / tensors.safetensors)` pair, an output directory `<hf_out_dir>`, and optional base checkpoint metadata (`config.json`, `tokenizer.json`) [not-implemented: `export_model` CLI, Python API, and browser ES module].
2. [architecture-mapper](../components/architecture-mapper.md) resolves the model family (`gpt2`, `llama`, `gemma`, `vlm`, `smolvlm`, or native `.sel` causal decoder mapped onto `GPT2LMHeadModel` / `LlamaForCausalLM`) and validates all required `p::<module><layer>.<param>` shapes against inferred or supplied architectural dimensions `(NL, DM, NH, NKV, DK, DH, V)` [not-implemented: reverse `p::*` to Hugging Face schema inverter].
3. [architecture-mapper](../components/architecture-mapper.md) inverts every ingestion reshape and transpose losslessly:
   - **GPT-2**: re-fuses `[NH, DK, DM]` `Q, K, V` heads and transposes projections back into `Conv1D` `[in, out]` `attn.c_attn.weight`, `attn.c_proj.weight`, `mlp.c_fc.weight`, and `mlp.c_proj.weight`.
   - **Llama / Qwen2 / SmolLM2**: flattens `[NKV, NG, DK, DM]` and `[NKV, DK, DM]` GQA tensors back to `[NH*DK, DM]` `q_proj.weight`, `[NKV*DK, DM]` `k_proj.weight`/`v_proj.weight`, `[DM, NH*DK]` `o_proj.weight`, and `gate_proj`/`up_proj`/`down_proj`.
   - **Gemma**: restores unit-offset `RMSNorm` scales (`w_hf = w_sel - 1`) and `GeGLU` weights.
   - **VLMs (`vlm`, `smolvlm`)**: un-flattens `[DV, C*P*P]` patch embeddings back to 4D `(DV, C, P, P)` `Conv2d` kernels, un-shuffles `[SF^2, DM, DV]` pixel-shuffle `Wc` connectors, and emits both `vision_model.*` and `language_model.*` hierarchies, honoring `tie_word_embeddings` without duplicating `lm_head.weight` [not-implemented: reverse weight-layout transforms across all five families].
4. [safetensors-codec](../components/safetensors-codec.md) writes 8-byte-aligned `<hf_out_dir>/model.safetensors` (or size-sharded `model-00001-of-NNNNN.safetensors` + `model.safetensors.index.json` above configurable shard thresholds) in `F32`, `BF16`, or `F16`, stripping non-checkpoint `.sel` auxiliary buffers (`Cos`, `Sin`, `Rot`, `Ps`, `Iv`, `It`, `Toks`, `Patches`, and 0D dimension scalars) [not-implemented: auxiliary-buffer stripping and optional multi-shard `.safetensors` emission].
5. exporter writes canonical `config.json`, `generation_config.json`, pass-through or byte-level BPE `tokenizer.json` / `tokenizer_config.json`, and a `README.md` Hugging Face Model Card recording `.sel` source provenance, parameter count, and optional push via `huggingface_hub.upload_folder` (`--push-to-hub <repo_id>`) [not-implemented: `config.json` synthesis, model-card provenance generation, and `--push-to-hub` upload].

## failure modes

- missing `p::*` layer tensor or inconsistent head/hidden dimensions across layers: raises `KeyError` or `ValueError` naming the exact missing binding before writing `<hf_out_dir>`.
- native `.sel` model uses non-standard activation or attention structure with no lossless mapping into target Hugging Face `architectures`: refuses export explicitly with `ValueError` rather than emitting silently mismatched `config.json` metadata.
- round-trip `hf -> sel -> hf` tensor diff exceeds `0` ulp on `F32` (or `0` bit-diff on `BF16` round-trip without intermediate training updates): round-trip isomorphism check fails.
