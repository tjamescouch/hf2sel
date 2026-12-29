# architecture-mapper

detects supported hugging face model families from `config.json` and transforms raw checkpoint tensors into selection calculus parameters, rotary tables, and multimodal selectors.

## state

- parsed `config.json` dictionary (including nested `vision_config` and `text_config` for multimodal models)
- resolved family tag: `gpt2`, `llama`, `gemma`, `vlm`, or `smolvlm`
- emitted archive payload: `p::*` learnable weights, 0D `float64` dimension and epsilon constants, precomputed `Cos`/`Sin`/`Rot` RoPE matrices, `Ps` pixel-shuffle gather tensor, `Iv`/`It` modality placement matrices, and zero-initialized `Toks` and `Patches` input slots
- `dims` metadata dictionary recording resolved sequence, head, layer, vocabulary, vision patch dimensions, and `tied_embeddings` status

## capabilities

- classify checkpoints into `gpt2`, `llama`, `gemma`, `vlm`, or `smolvlm` from `model_type`, `architectures`, `vision_config`, and `scale_factor`, or accept an explicit family override
- map **GPT-2** (`gpt2`): transpose `Conv1D` weights (`[in, out] -> [out, in]`) while accepting standard `[out, in]` linear weights, split packed `c_attn` into `[NH, DK, DM]` Q/K/V heads and `[NH, DM, DK]` output projections, map affine `LayerNorm` and MLP weights, and slice learned positional embeddings `wpe[:L]`
- map **Llama 2/3, Mistral, SmolLM2, and Qwen2 / Qwen2.5** (`llama`): reshape GQA projections into `[NKV, NG, DK, DM]` query heads (`NG = NH / NKV`), `[NKV, DK, DM]` key/value heads, and `[NKV, NG, DM, DK]` output projections, populate optional QKV biases (emitting zeros when absent and preserving Qwen2/2.5 QKV biases), map `RMSNorm` and `SwiGLU` (`gate_proj`, `up_proj`, `down_proj`), and precompute half-split RoPE tables
- map **Gemma 1 / Gemma 2** (`gemma`): map bias-free RoPE-GQA projections, unit-offset `(1 + w)` `RMSNorm` weights, `GeGLU` MLP weights, and `sqrt(DM)` token embedding scaling [partial: Gemma 2 attention/logit soft-capping, sliding-window masks, and extra post-attention/post-FFN norms are not modeled]
- map **LLaVA / PaliGemma Visual LLMs** (`vlm`): flatten 2D patch convolution weights (`[DV, C, P, P] -> [DV, C*P*P]`), map `NVL` bidirectional `ViT` or `SigLIP` encoder layers plus optional `post_layernorm` (defaulting to identity scale/shift when absent) and 2-layer `GELU` projector (`linear_1`, `linear_2`), and construct `Iv[L, NI]` and `It[L, L]` modality selectors for `L = NI + NT` [partial: `detect_family` matches `qwen2_vl` to `vlm`, but dynamic resolution tiling and multimodal 3D M-RoPE are not implemented]
- map **SmolVLM / Idefics3 Visual LLMs** (`smolvlm`): map `SigLIP` `tanh`-`GELU` vision layers, build the exact `SF x SF` (`scale_factor`, default `4`) `pixel_shuffle` gather tensor `Ps[SF^2, NV, NI]` (`NV = NI / SF^2`), reshape bias-free `modality_projection.proj.weight` (`[DM, SF^2 * DV]`) into `Wc[SF^2, DM, DV]`, and fuse `NV` visual tokens with `NT` text tokens in the `RoPE-GQA-SwiGLU` decoder
- detect tied token and LM-head embeddings (`tie_word_embeddings=true`, missing `lm_head.weight`, or `lm_head.weight` bitwise equal to `Em`) across all five families and omit redundant `Wo[V, DM]` weights
- convert normalized `(H, W, C)` RGB images into `(NI, C * P * P)` patch matrices ordered identically to flattened `(C, P, P)` `Conv2d` kernels
- map Mixture-of-Experts (`Mixtral`, `Qwen2-MoE`, `DeepSeek`), Mamba/SSM, encoder-decoder, or `trust_remote_code` custom-code architectures [not-implemented: only the five dense transformer and VLM families above are supported]

## interfaces

exposes:
- `detect_family(cfg)` - returns canonical family name or raises `ValueError`
- `build_rope_tables(seq_len, head_dim, theta=10000.0, dtype=float32)` - returns `(Cos[L, DK], Sin[L, DK], Rot[DK, DK])`
- `patchify_image(image_hwc, patch_size)` - returns contiguous `float32` patch matrix `(NI, C * P * P)`

depends on:
- decoded checkpoint weight map from [safetensors-codec](safetensors-codec.md)

## invariants

- `param_count` equals the total element count across all payload tensors whose key begins with `p::`
- when `dims["tied_embeddings"]` is `True`, neither `p::out0.Wo` nor `p::l_out0.Wo` exists in the payload
- `NH % NKV == 0`, RoPE `DK % 2 == 0`, GPT-2 `seq_len <= wpe.shape[0]`, image `H % P == 0` and `W % P == 0`, and SmolVLM patch grid `(GH % SF == 0, GW % SF == 0)` are enforced with `ValueError`
- RoPE `Rot[DK, DK]` maps `[x1, x2]` to `[-x2, x1]` across the half-split boundary `DK / 2`
