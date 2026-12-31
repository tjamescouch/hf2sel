# architecture-mapper

detects supported hugging face model families from `config.json` and maps checkpoint weights into `.sel` parameter layouts, rotary tables, and multimodal selectors.

## state

- parsed `config.json` (including nested `vision_config` and `text_config`) and resolved family tag (`gpt2`, `llama`, `gemma`, `vlm`, or `smolvlm`)
- output tensor payload: `p::*` learnable weights, 0D `float64` dimension/epsilon scalars, `Cos`/`Sin`/`Rot` RoPE tables, `Ps` pixel-shuffle gather tensor, `Iv`/`It` modality selectors, and zero-initialized `Toks`/`Patches` input slots
- `dims` summary dictionary including `tied_embeddings`

## capabilities

- classify checkpoints into `gpt2`, `llama`, `gemma`, `vlm`, or `smolvlm` from `model_type`, `architectures`, `vision_config`, and `scale_factor`, or honor an explicit `--family` override
- reject unsupported families (`gemma2`, `qwen3`, `paligemma`, `qwen2_vl`) and CLIP-style LLaVA vision towers with `ValueError` rather than emitting a silently mismatched `.sel` program
- map **GPT-2** (`gpt2`): detect `Conv1D` vs `Linear` from fused `c_attn` shape, transpose `Conv1D` weights (`[in, out] -> [out, in]`) including square `attn.c_proj`, split fused `c_attn` into `[NH, DK, DM]` Q/K/V heads and `[NH, DM, DK]` output heads, honor `activation_function` (`gelu_new` default), map affine `LayerNorm` and MLP weights, and slice `wpe[:L]`
- map **Llama 2/3, Mistral, SmolLM2, and Qwen2 / Qwen2.5** (`llama`): reshape GQA projections into `[NKV, NG, DK, DM]` queries (`NG = NH / NKV`), `[NKV, DK, DM]` keys/values, and `[NKV, NG, DM, DK]` outputs, preserve or zero-fill QKV biases, map `RMSNorm` and `SwiGLU`, precompute half-split RoPE tables, apply HuggingFace `llama3` RoPE frequency scaling when present, and emit `WIN` for optional sliding-window masks
- map **Gemma 1** (`gemma`): map bias-free RoPE-GQA weights, unit-offset `(1 + w)` `RMSNorm` scales, tanh-approx `GeGLU` MLP weights, and `sqrt(DM)` embedding scaling. Gemma 2 checkpoints raise `ValueError` because soft-capping, alternating sliding windows, `query_pre_attn_scalar`, and extra feed-forward RMSNorms are not modeled
- map **patch-only ViT/SigLIP VLMs** (`vlm`) and **SmolVLM / Idefics3** (`smolvlm`) multimodal decoders: flatten `(DV, C, P, P)` patch kernels to `[DV, C*P*P]`, map `NVL` bidirectional `ViT`/`SigLIP` blocks, optional `post_layernorm`, and 2-layer `GELU` or `SF x SF` `pixel_shuffle` (`Ps[SF^2, NV, NI]` + `Wc[SF^2, DM, DV]`) connectors, and construct `Iv`/`It` modality placement matrices. Stock LLaVA CLIP towers, PaliGemma, and Qwen2-VL raise `ValueError`
- ingest standalone vision-language `SigLIP` and `ViT` patch-encoder checkpoints (`google/siglip-*`, `google/vit-*`, CLIP vision towers) directly to a single-source `.sel` embedding/classification program (including `[CLS]` token prepending, 2D interpolated positional embeddings, and multi-head MAP attention pooling heads) without requiring a paired causal LLM decoder [not-implemented: vision-language SigLIP / ViT patch-encoder lowering to single-source .sel]
- detect tied word and LM-head embeddings (`tie_word_embeddings=true`, omitted `lm_head.weight`, or `lm_head.weight == Em`) across all families and omit duplicate `Wo[V, DM]` tensors
- convert normalized `(H, W, C)` RGB arrays into `(NI, C * P * P)` patch matrices matching flattened `(C, P, P)` `Conv2d` kernels (`patchify_image`)
- invert `p::*` parameter bindings across `gpt2`, `llama`, `gemma`, `vlm`, `smolvlm`, and native `.sel` causal transformers (`babytalk` / `bigbabytalk`) back into canonical Hugging Face `state_dict` tensor names, 4D `Conv2d` patch kernels, `Conv1D` transposes, and synthesized `config.json` schemas with exact `F32`/`BF16` round-trip bit identity when weights are unmodified [not-implemented: reverse `sel -> hf` parameter and `config.json` schema mapper]
- map Mixture-of-Experts (`Mixtral`, `Qwen2-MoE`, `DeepSeek`), Mamba/SSM, encoder-decoder, or `trust_remote_code` architectures [not-implemented: raises `ValueError` outside the supported dense families]

## interfaces

exposes:
- `detect_family(cfg)` -> canonical family string
- `build_rope_tables(seq_len, head_dim, theta=10000.0, dtype=float32)` -> `(Cos, Sin, Rot)`
- `patchify_image(image_hwc, patch_size)` -> `Patches[NI, C * P * P]`

depends on:
- decoded checkpoint tensors from [safetensors-codec](safetensors-codec.md)

## invariants

- `param_count` equals the sum of element counts across all `p::*` payload tensors
- when `dims["tied_embeddings"]` is `True`, neither `p::out0.Wo` nor `p::l_out0.Wo` is emitted
- `NH % NKV == 0`, RoPE `DK % 2 == 0`, GPT-2 `seq_len <= wpe.shape[0]`, image `H % P == 0` and `W % P == 0`, and SmolVLM `(GH % SF == 0, GW % SF == 0)` are enforced with `ValueError`
- RoPE `Rot[DK, DK]` maps `[x1, x2]` to `[-x2, x1]` across `DK / 2`
