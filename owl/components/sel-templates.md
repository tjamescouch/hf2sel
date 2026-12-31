# sel-templates

canonical 26–53 line selection calculus (`.sel`) templates for the supported transformer and vision-language families.

## state

- five packaged templates under `hf2sel/templates/`:
  - `gpt2.sel` (27 lines): learned positional encoding, affine `LayerNorm`, causal `MHA`, HF `gelu_new` tanh GELU by default
  - `llama.sel` (26 lines): `RMSNorm`, half-split `RoPE`, optional sliding-window mask `WIN`, `GQA` with QKV bias slots, `SwiGLU`
  - `gemma.sel` (26 lines): `sqrt(DM)` embedding scale, `(1 + w)` `RMSNorm`, bias-free `RoPE-GQA`, tanh-approx `GeGLU`
  - `vlm.sel` (50 lines): bidirectional `ViT`/`SigLIP` patch tower, 2-layer `GELU` projector, `Iv`/`It` modality fusion, causal `RoPE-GQA-SwiGLU` decoder
  - `smolvlm.sel` (53 lines): bidirectional `SigLIP` `tanh`-`GELU` tower, `Ps` `pixel_shuffle` + linear connector `Wc`, `Iv`/`It` fusion, causal `RoPE-GQA-SwiGLU` decoder
- rendered `model.sel` specialized for tied (`Em`) or untied (`Wo`) vocabulary projection

## capabilities

- define both forward inference (`logits`) and symbolic reverse-mode next-token training loss (`fit = @ +[i: 0..L-2] xent(...[i], Toks[i+1]) / (L - 1)`) in one self-contained `.sel` file
- express scaled dot-product attention as `E[j ~ %[j; sqrt(dk)] (M[i, j] - q . k)] v[j]` (with upper-triangular `1e9` causal mask `M` on decoders and `0.0` on bidirectional vision towers) so `sel2metal` pattern-matches fused tiled FlashAttention
- specialize output projection cleanly between tied `Em` (`map(\x. Em x)`) and untied `Wo[V, DM]` across all five templates
- compose `NL` decoder blocks and `NVL` vision blocks via operator exponentiation `((attn >> ffn) ** NL)` [partial: `sel2metal` currently unrolls `** NL` prior to autodiff and shader emission]
- provide a standalone single-source `siglip.sel` / `vit.sel` patch-encoder template (patch linear/conv projection inside `.sel`, `[CLS]` or MAP pooling, L2-normalized image features, and contrastive loss `@`) [not-implemented: vision-language SigLIP / ViT patch-encoder lowering to single-source .sel]
- express stateful `KV`-cached `O(L)` single-token autoregressive decoding or sub-32-bit quantized group contractions in `.sel` [not-implemented: templates express full-sequence `[L, DM]` float graphs]

## interfaces

exposes (in emitted `model.sel`):
- `logits` - `[L, V]` vocabulary logit tensor
- `fit` - differentiable scalar cross-entropy selection (`@`) over `L` tokens

depends on:
- `p::*` weights, 0D scalar dimensions/epsilons, and `Cos`/`Sin`/`Rot`/`Ps`/`Iv`/`It`/`Toks`/`Patches` tensors from [architecture-mapper](architecture-mapper.md)

## invariants

- every rendered `model.sel` is valid Selection Calculus syntax with zero Python, C++, Metal, CUDA, or WGSL target code
- 0-indexed module parameter names produced by `** NL` and `** NVL` match `p::<module><idx>.<param>` archive keys one-to-one
- tied models declare `Em` once for both token lookup and output projection; untied models declare a separate `Wo[V, DM]`
