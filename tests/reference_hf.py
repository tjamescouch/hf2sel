"""Independent NumPy/SciPy reference forward passes for GPT-2, Llama/Qwen2, Gemma, and Visual LLMs.

Used solely by `tests/test_hf2sel.py` as an external differential oracle against `sel2metal run model.sel logits`.
"""

from __future__ import annotations

import math
from typing import Any, Mapping
import numpy as np
from scipy.special import erf


def _gelu(x: np.ndarray) -> np.ndarray:
    return 0.5 * x * (1.0 + erf(x / math.sqrt(2.0)))


def _gelu_tanh(x: np.ndarray) -> np.ndarray:
    return 0.5 * x * (1.0 + np.tanh(math.sqrt(2.0 / math.pi) * (x + 0.044715 * (x ** 3))))


def _gpt2_gelu(cfg: Mapping[str, Any]):
    act = str(cfg.get("activation_function", "gelu_new")).lower()
    if act in ("gelu", "gelu_python", "gelu_accurate"):
        return _gelu
    return _gelu_tanh


def _silu(x: np.ndarray) -> np.ndarray:
    return x / (1.0 + np.exp(-x))


def _layernorm(x: np.ndarray, w: np.ndarray, b: np.ndarray, eps: float) -> np.ndarray:
    mu = np.mean(x, axis=-1, keepdims=True)
    var = np.mean((x - mu) ** 2, axis=-1, keepdims=True)
    return w * ((x - mu) / np.sqrt(var + eps)) + b


def _rmsnorm(x: np.ndarray, w: np.ndarray, eps: float, unit_offset: bool = False) -> np.ndarray:
    rms = np.sqrt(np.mean(x * x, axis=-1, keepdims=True) + eps)
    scale = (1.0 + w) if unit_offset else w
    return scale * (x / rms)


def _softmax(scores: np.ndarray) -> np.ndarray:
    s = scores - np.max(scores, axis=-1, keepdims=True)
    e = np.exp(s)
    return e / np.sum(e, axis=-1, keepdims=True)


def _apply_half_split_rope(x: np.ndarray, theta: float, rope_scaling: Mapping[str, Any] | None = None) -> np.ndarray:
    # x: (L, n_heads, dk)
    l_len, _, dk = x.shape
    half = dk // 2
    inv_freq = 1.0 / (float(theta) ** (np.arange(0, dk, 2, dtype=np.float64) / float(dk)))
    if rope_scaling:
        from hf2sel.ingest import _apply_rope_scaling

        inv_freq = _apply_rope_scaling(inv_freq, rope_scaling)
    angles = np.arange(l_len, dtype=np.float64)[:, None] * inv_freq[None, :]  # (L, half)
    cos = np.cos(angles)[:, None, :]
    sin = np.sin(angles)[:, None, :]
    x1 = x[..., :half]
    x2 = x[..., half:]
    return np.concatenate([x1 * cos - x2 * sin, x2 * cos + x1 * sin], axis=-1)


def ref_gpt2_forward(cfg: Mapping[str, Any], w: Mapping[str, np.ndarray], toks: np.ndarray) -> np.ndarray:
    dm = int(cfg["n_embd"])
    nh = int(cfg["n_head"])
    nl = int(cfg["n_layer"])
    dk = dm // nh
    eps = float(cfg.get("layer_norm_epsilon", 1e-5))
    l_len = len(toks)

    wte = w["transformer.wte.weight"].astype(np.float64)
    wpe = w["transformer.wpe.weight"].astype(np.float64)
    x = wte[toks] + wpe[:l_len]
    causal = np.triu(np.full((l_len, l_len), -1e9, dtype=np.float64), k=1)

    for l in range(nl):
        p = f"transformer.h.{l}."
        nx = _layernorm(x, w[f"{p}ln_1.weight"].astype(np.float64), w[f"{p}ln_1.bias"].astype(np.float64), eps)
        qkv = nx @ w[f"{p}attn.c_attn.weight"].astype(np.float64) + w[f"{p}attn.c_attn.bias"].astype(np.float64)
        q, k, v = np.split(qkv, 3, axis=-1)
        q = q.reshape(l_len, nh, dk).transpose(1, 0, 2)
        k = k.reshape(l_len, nh, dk).transpose(1, 0, 2)
        v = v.reshape(l_len, nh, dk).transpose(1, 0, 2)
        att = _softmax((q @ np.swapaxes(k, -1, -2)) / math.sqrt(dk) + causal[None, :, :])
        ctx = (att @ v).transpose(1, 0, 2).reshape(l_len, dm)
        x = x + (ctx @ w[f"{p}attn.c_proj.weight"].astype(np.float64) + w[f"{p}attn.c_proj.bias"].astype(np.float64))

        nx2 = _layernorm(x, w[f"{p}ln_2.weight"].astype(np.float64), w[f"{p}ln_2.bias"].astype(np.float64), eps)
        h = _gpt2_gelu(cfg)(nx2 @ w[f"{p}mlp.c_fc.weight"].astype(np.float64) + w[f"{p}mlp.c_fc.bias"].astype(np.float64))
        x = x + (h @ w[f"{p}mlp.c_proj.weight"].astype(np.float64) + w[f"{p}mlp.c_proj.bias"].astype(np.float64))

    xf = _layernorm(x, w["transformer.ln_f.weight"].astype(np.float64), w["transformer.ln_f.bias"].astype(np.float64), eps)
    lm_w = w.get("lm_head.weight", wte).astype(np.float64)
    return xf @ lm_w.T


def ref_llama_or_gemma_hidden(
    cfg: Mapping[str, Any],
    w: Mapping[str, np.ndarray],
    x: np.ndarray,
    *,
    gemma: bool = False,
    prefix: str = "model.",
) -> np.ndarray:
    dm = int(cfg["hidden_size"])
    nh = int(cfg["num_attention_heads"])
    nkv = int(cfg.get("num_key_value_heads", nh))
    ng = nh // nkv
    dk = int(cfg.get("head_dim", dm // nh))
    nl = int(cfg["num_hidden_layers"])
    eps = float(cfg.get("rms_norm_eps", 1e-6))
    theta = float(cfg.get("rope_theta", 10000.0))
    rope_scaling = cfg.get("rope_scaling") or cfg.get("rope_parameters")
    l_len = x.shape[0]
    causal = np.triu(np.full((l_len, l_len), -1e9, dtype=np.float64), k=1)
    window = cfg.get("sliding_window")
    use_sliding = cfg.get("use_sliding_window")
    if window is not None and use_sliding is not False and int(window) > 0:
        idx = np.arange(l_len)
        too_far = (idx[:, None] - idx[None, :]) >= int(window)
        causal = np.where(too_far, -1e9, causal)

    for l in range(nl):
        lp = f"{prefix}layers.{l}."
        nx = _rmsnorm(x, w[f"{lp}input_layernorm.weight"].astype(np.float64), eps, unit_offset=gemma)
        q = nx @ w[f"{lp}self_attn.q_proj.weight"].astype(np.float64).T
        k = nx @ w[f"{lp}self_attn.k_proj.weight"].astype(np.float64).T
        v = nx @ w[f"{lp}self_attn.v_proj.weight"].astype(np.float64).T
        if f"{lp}self_attn.q_proj.bias" in w:
            q = q + w[f"{lp}self_attn.q_proj.bias"].astype(np.float64)
            k = k + w[f"{lp}self_attn.k_proj.bias"].astype(np.float64)
            v = v + w[f"{lp}self_attn.v_proj.bias"].astype(np.float64)

        q = _apply_half_split_rope(q.reshape(l_len, nh, dk), theta, rope_scaling=rope_scaling)
        k = _apply_half_split_rope(k.reshape(l_len, nkv, dk), theta, rope_scaling=rope_scaling)
        v = v.reshape(l_len, nkv, dk)
        # Repeat KV heads for GQA
        k_rep = np.repeat(k, ng, axis=1).transpose(1, 0, 2)
        v_rep = np.repeat(v, ng, axis=1).transpose(1, 0, 2)
        q_t = q.transpose(1, 0, 2)

        att = _softmax((q_t @ np.swapaxes(k_rep, -1, -2)) / math.sqrt(dk) + causal[None, :, :])
        ctx = (att @ v_rep).transpose(1, 0, 2).reshape(l_len, nh * dk)
        x = x + ctx @ w[f"{lp}self_attn.o_proj.weight"].astype(np.float64).T

        nx2 = _rmsnorm(x, w[f"{lp}post_attention_layernorm.weight"].astype(np.float64), eps, unit_offset=gemma)
        gate = nx2 @ w[f"{lp}mlp.gate_proj.weight"].astype(np.float64).T
        up = nx2 @ w[f"{lp}mlp.up_proj.weight"].astype(np.float64).T
        act = _gelu_tanh(gate) if gemma else _silu(gate)
        x = x + (act * up) @ w[f"{lp}mlp.down_proj.weight"].astype(np.float64).T

    xf = _rmsnorm(x, w[f"{prefix}norm.weight"].astype(np.float64), eps, unit_offset=gemma)
    em = w[f"{prefix}embed_tokens.weight"].astype(np.float64)
    tie = bool(cfg.get("tie_word_embeddings", False))
    lm_key = "language_model.lm_head.weight" if prefix.startswith("language_model.") else "lm_head.weight"
    lm_w = em if (tie or lm_key not in w) else w[lm_key].astype(np.float64)
    return xf @ lm_w.T


def ref_llama_or_gemma_forward(
    cfg: Mapping[str, Any],
    w: Mapping[str, np.ndarray],
    toks: np.ndarray,
    *,
    gemma: bool = False,
) -> np.ndarray:
    em = w["model.embed_tokens.weight"].astype(np.float64)
    x = em[toks]
    if gemma:
        x = x * math.sqrt(float(cfg["hidden_size"]))
    return ref_llama_or_gemma_hidden(cfg, w, x, gemma=gemma, prefix="model.")


def ref_vlm_forward(
    cfg: Mapping[str, Any],
    w: Mapping[str, np.ndarray],
    image_hwc: np.ndarray,
    text_toks: np.ndarray,
) -> np.ndarray:
    vcfg = cfg["vision_config"]
    tcfg = cfg["text_config"]
    dv = int(vcfg["hidden_size"])
    nhv = int(vcfg["num_attention_heads"])
    dkv = dv // nhv
    nvl = int(vcfg["num_hidden_layers"])
    p = int(vcfg["patch_size"])
    veps = float(vcfg.get("layer_norm_eps", 1e-6))

    # Exact 2D strided patch convolution on (H, W, C) image
    img = image_hwc.astype(np.float64)
    h, wid, _ = img.shape
    wp_conv = w["vision_tower.vision_model.embeddings.patch_embedding.weight"].astype(np.float64)  # (DV, C, P, P)
    bp_conv = w["vision_tower.vision_model.embeddings.patch_embedding.bias"].astype(np.float64)
    vis_tokens = []
    for r in range(0, h, p):
        for col in range(0, wid, p):
            patch_chw = np.transpose(img[r : r + p, col : col + p, :], (2, 0, 1))
            vis_tokens.append(np.tensordot(wp_conv, patch_chw, axes=([1, 2, 3], [0, 1, 2])) + bp_conv)
    vx = np.stack(vis_tokens, axis=0)  # (NI, DV)
    ni = vx.shape[0]
    vx = vx + w["vision_tower.vision_model.embeddings.position_embedding.weight"].astype(np.float64)[:ni]

    for l in range(nvl):
        lp = f"vision_tower.vision_model.encoder.layers.{l}."
        nx = _layernorm(vx, w[f"{lp}layer_norm1.weight"].astype(np.float64), w[f"{lp}layer_norm1.bias"].astype(np.float64), veps)
        q = (nx @ w[f"{lp}self_attn.q_proj.weight"].astype(np.float64).T + w[f"{lp}self_attn.q_proj.bias"].astype(np.float64)).reshape(ni, nhv, dkv).transpose(1, 0, 2)
        k = (nx @ w[f"{lp}self_attn.k_proj.weight"].astype(np.float64).T + w[f"{lp}self_attn.k_proj.bias"].astype(np.float64)).reshape(ni, nhv, dkv).transpose(1, 0, 2)
        v = (nx @ w[f"{lp}self_attn.v_proj.weight"].astype(np.float64).T + w[f"{lp}self_attn.v_proj.bias"].astype(np.float64)).reshape(ni, nhv, dkv).transpose(1, 0, 2)
        att = _softmax((q @ np.swapaxes(k, -1, -2)) / math.sqrt(dkv))
        ctx = (att @ v).transpose(1, 0, 2).reshape(ni, dv)
        vx = vx + (ctx @ w[f"{lp}self_attn.out_proj.weight"].astype(np.float64).T + w[f"{lp}self_attn.out_proj.bias"].astype(np.float64))

        nx2 = _layernorm(vx, w[f"{lp}layer_norm2.weight"].astype(np.float64), w[f"{lp}layer_norm2.bias"].astype(np.float64), veps)
        hm = _gelu(nx2 @ w[f"{lp}mlp.fc1.weight"].astype(np.float64).T + w[f"{lp}mlp.fc1.bias"].astype(np.float64))
        vx = vx + (hm @ w[f"{lp}mlp.fc2.weight"].astype(np.float64).T + w[f"{lp}mlp.fc2.bias"].astype(np.float64))

    vx = _layernorm(
        vx,
        w["vision_tower.vision_model.post_layernorm.weight"].astype(np.float64),
        w["vision_tower.vision_model.post_layernorm.bias"].astype(np.float64),
        veps,
    )
    proj = _gelu(vx @ w["multi_modal_projector.linear_1.weight"].astype(np.float64).T + w["multi_modal_projector.linear_1.bias"].astype(np.float64))
    vis_emb = proj @ w["multi_modal_projector.linear_2.weight"].astype(np.float64).T + w["multi_modal_projector.linear_2.bias"].astype(np.float64)

    em = w["language_model.model.embed_tokens.weight"].astype(np.float64)
    txt_emb = em[text_toks]
    fused = np.concatenate([vis_emb, txt_emb], axis=0)
    return ref_llama_or_gemma_hidden(tcfg, w, fused, gemma=False, prefix="language_model.model.")


def ref_smolvlm_forward(
    cfg: Mapping[str, Any],
    w: Mapping[str, np.ndarray],
    image_hwc: np.ndarray,
    text_toks: np.ndarray,
) -> np.ndarray:
    """Exact HuggingFace Idefics3 / SmolVLM forward pass (SigLIP Tanh-GELU + Idefics3Connector.pixel_shuffle + VLlama3 GQA)."""
    vcfg = cfg["vision_config"]
    tcfg = cfg["text_config"]
    dv = int(vcfg["hidden_size"])
    nhv = int(vcfg["num_attention_heads"])
    dkv = dv // nhv
    nvl = int(vcfg["num_hidden_layers"])
    p = int(vcfg["patch_size"])
    sf = int(cfg["scale_factor"])
    veps = float(vcfg.get("layer_norm_eps", 1e-6))

    img = image_hwc.astype(np.float64)
    h, wid, _ = img.shape
    wp_conv = w["model.vision_model.embeddings.patch_embedding.weight"].astype(np.float64)
    bp_conv = w["model.vision_model.embeddings.patch_embedding.bias"].astype(np.float64)
    vis_tokens = []
    for r in range(0, h, p):
        for col in range(0, wid, p):
            patch_chw = np.transpose(img[r : r + p, col : col + p, :], (2, 0, 1))
            vis_tokens.append(np.tensordot(wp_conv, patch_chw, axes=([1, 2, 3], [0, 1, 2])) + bp_conv)
    vx = np.stack(vis_tokens, axis=0)
    ni = vx.shape[0]
    vx = vx + w["model.vision_model.embeddings.position_embedding.weight"].astype(np.float64)[:ni]

    for l in range(nvl):
        lp = f"model.vision_model.encoder.layers.{l}."
        nx = _layernorm(vx, w[f"{lp}layer_norm1.weight"].astype(np.float64), w[f"{lp}layer_norm1.bias"].astype(np.float64), veps)
        q = (nx @ w[f"{lp}self_attn.q_proj.weight"].astype(np.float64).T + w[f"{lp}self_attn.q_proj.bias"].astype(np.float64)).reshape(ni, nhv, dkv).transpose(1, 0, 2)
        k = (nx @ w[f"{lp}self_attn.k_proj.weight"].astype(np.float64).T + w[f"{lp}self_attn.k_proj.bias"].astype(np.float64)).reshape(ni, nhv, dkv).transpose(1, 0, 2)
        v = (nx @ w[f"{lp}self_attn.v_proj.weight"].astype(np.float64).T + w[f"{lp}self_attn.v_proj.bias"].astype(np.float64)).reshape(ni, nhv, dkv).transpose(1, 0, 2)
        att = _softmax((q @ np.swapaxes(k, -1, -2)) / math.sqrt(dkv))
        ctx = (att @ v).transpose(1, 0, 2).reshape(ni, dv)
        vx = vx + (ctx @ w[f"{lp}self_attn.out_proj.weight"].astype(np.float64).T + w[f"{lp}self_attn.out_proj.bias"].astype(np.float64))

        nx2 = _layernorm(vx, w[f"{lp}layer_norm2.weight"].astype(np.float64), w[f"{lp}layer_norm2.bias"].astype(np.float64), veps)
        hm = _gelu_tanh(nx2 @ w[f"{lp}mlp.fc1.weight"].astype(np.float64).T + w[f"{lp}mlp.fc1.bias"].astype(np.float64))
        vx = vx + (hm @ w[f"{lp}mlp.fc2.weight"].astype(np.float64).T + w[f"{lp}mlp.fc2.bias"].astype(np.float64))

    vx = _layernorm(
        vx,
        w["model.vision_model.post_layernorm.weight"].astype(np.float64),
        w["model.vision_model.post_layernorm.bias"].astype(np.float64),
        veps,
    )

    # Exact HuggingFace Idefics3Connector.pixel_shuffle
    gh = gw = int(round(ni ** 0.5))
    shuf = vx.reshape(1, gh, gw, dv).reshape(1, gh, gw // sf, dv * sf).transpose(0, 2, 1, 3)
    shuf = shuf.reshape(1, gw // sf, gh // sf, dv * (sf * sf)).transpose(0, 2, 1, 3).reshape(ni // (sf * sf), dv * (sf * sf))
    vis_emb = shuf @ w["model.connector.modality_projection.proj.weight"].astype(np.float64).T

    em = w["model.text_model.embed_tokens.weight"].astype(np.float64)
    txt_emb = em[text_toks]
    fused = np.concatenate([vis_emb, txt_emb], axis=0)
    return ref_llama_or_gemma_hidden(tcfg, w, fused, gemma=False, prefix="model.text_model.")
