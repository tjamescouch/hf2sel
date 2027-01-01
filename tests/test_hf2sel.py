"""Differential test suite for hf2sel across GPT-2, Llama GQA, Qwen2 BF16, Gemma, and Visual LLMs on CPU & Metal GPU."""

from __future__ import annotations

import json
import os
from pathlib import Path
import subprocess
from typing import Dict
import numpy as np
import pytest

from hf2sel import ingest_model, load_safetensors, patchify_image
from hf2sel.ingest import save_safetensors_file
from tests.reference_hf import (
    ref_gpt2_forward,
    ref_llama_or_gemma_forward,
    ref_smolvlm_forward,
    ref_vlm_forward,
)

SEL2METAL = Path(
    os.environ.get(
        "SEL2METAL",
        "/Users/jamescouch/dev/sel2metal/build/sel2metal",
    )
)
BACKENDS = [
    b.strip()
    for b in os.environ.get(
        "HF2SEL_BACKENDS",
        "cpu,metal-f32" if os.uname().sysname == "Darwin" else "cpu",
    ).split(",")
    if b.strip()
]


def _run_sel2metal(sel_path: Path, npz_path: Path, backend: str, overrides: Dict[str, np.ndarray], tmp_path: Path) -> np.ndarray:
    with np.load(npz_path, allow_pickle=False) as z:
        payload = {k: z[k] for k in z.files}
    payload.update(overrides)
    run_in = tmp_path / f"in_{backend}.npz"
    run_out = tmp_path / f"out_{backend}.npz"
    np.savez(run_in, **payload)
    proc = subprocess.run(
        [str(SEL2METAL), "run", str(sel_path), "logits", "--data", str(run_in), "--backend", backend, "--out", str(run_out)],
        capture_output=True,
        text=True,
    )
    assert proc.returncode == 0, f"sel2metal ({backend}) failed:\n{proc.stderr}\n{proc.stdout}"
    with np.load(run_out, allow_pickle=False) as z:
        return np.asarray(z["logits"], dtype=np.float64)


def _rand(rng: np.random.Generator, *shape: int, scale: float = 0.15) -> np.ndarray:
    return (rng.standard_normal(shape) * scale).astype(np.float32)


def test_gpt2_conv1d_cpu_and_metal(tmp_path: Path) -> None:
    rng = np.random.default_rng(101)
    dm, nh, dh, nl, v, max_p, seq_len = 24, 3, 64, 2, 48, 32, 9
    cfg = {
        "model_type": "gpt2",
        "architectures": ["GPT2LMHeadModel"],
        "n_embd": dm,
        "n_head": nh,
        "n_inner": dh,
        "n_layer": nl,
        "vocab_size": v,
        "n_positions": max_p,
        "layer_norm_epsilon": 1e-5,
        "activation_function": "gelu_new",
    }
    w: Dict[str, np.ndarray] = {
        "transformer.wte.weight": _rand(rng, v, dm),
        "transformer.wpe.weight": _rand(rng, max_p, dm),
        "transformer.ln_f.weight": 1.0 + _rand(rng, dm, scale=0.05),
        "transformer.ln_f.bias": _rand(rng, dm, scale=0.05),
    }
    for l in range(nl):
        p = f"transformer.h.{l}."
        w[f"{p}ln_1.weight"] = 1.0 + _rand(rng, dm, scale=0.05)
        w[f"{p}ln_1.bias"] = _rand(rng, dm, scale=0.05)
        # GPT-2 Conv1D layout: (in_features, out_features)
        w[f"{p}attn.c_attn.weight"] = _rand(rng, dm, 3 * dm)
        w[f"{p}attn.c_attn.bias"] = _rand(rng, 3 * dm, scale=0.05)
        w[f"{p}attn.c_proj.weight"] = _rand(rng, dm, dm)
        w[f"{p}attn.c_proj.bias"] = _rand(rng, dm, scale=0.05)
        w[f"{p}ln_2.weight"] = 1.0 + _rand(rng, dm, scale=0.05)
        w[f"{p}ln_2.bias"] = _rand(rng, dm, scale=0.05)
        w[f"{p}mlp.c_fc.weight"] = _rand(rng, dm, dh)
        w[f"{p}mlp.c_fc.bias"] = _rand(rng, dh, scale=0.05)
        w[f"{p}mlp.c_proj.weight"] = _rand(rng, dh, dm)
        w[f"{p}mlp.c_proj.bias"] = _rand(rng, dm, scale=0.05)

    hf_dir = tmp_path / "hf_gpt2"
    hf_dir.mkdir()
    (hf_dir / "config.json").write_text(json.dumps(cfg))
    save_safetensors_file(hf_dir / "model.safetensors", w)

    res = ingest_model(hf_dir, tmp_path / "out_gpt2", seq_len=seq_len)
    assert res.dims["tied_embeddings"] is True
    with np.load(res.npz_path, allow_pickle=False) as z:
        assert "p::out0.Wo" not in z.files
    toks = rng.integers(0, v, size=(seq_len,), dtype=np.int32)
    ref = ref_gpt2_forward(cfg, load_safetensors(hf_dir), toks)

    cpu_logits = _run_sel2metal(res.sel_path, res.npz_path, "cpu", {"Toks": toks}, tmp_path)
    assert np.max(np.abs(cpu_logits - ref)) < 1e-11
    if "metal-f32" in BACKENDS:
        gpu_logits = _run_sel2metal(res.sel_path, res.npz_path, "metal-f32", {"Toks": toks}, tmp_path)
        assert np.max(np.abs(gpu_logits - ref)) < 5e-5


@pytest.mark.parametrize("bf16,qkv_bias,tie", [(False, False, False), (True, True, True)])
def test_llama_and_qwen2_gqa_safetensors(tmp_path: Path, bf16: bool, qkv_bias: bool, tie: bool) -> None:
    rng = np.random.default_rng(202 if not bf16 else 303)
    dm, nh, nkv, dk, dh, nl, v, seq_len = 32, 4, 2, 8, 64, 2, 50, 10
    cfg = {
        "model_type": "qwen2" if qkv_bias else "llama",
        "hidden_size": dm,
        "num_attention_heads": nh,
        "num_key_value_heads": nkv,
        "intermediate_size": dh,
        "num_hidden_layers": nl,
        "vocab_size": v,
        "rms_norm_eps": 1e-5,
        "rope_theta": 10000.0,
        "tie_word_embeddings": tie,
    }
    w: Dict[str, np.ndarray] = {
        "model.embed_tokens.weight": _rand(rng, v, dm),
        "model.norm.weight": 1.0 + _rand(rng, dm, scale=0.05),
    }
    if not tie:
        w["lm_head.weight"] = _rand(rng, v, dm)
    for l in range(nl):
        lp = f"model.layers.{l}."
        w[f"{lp}input_layernorm.weight"] = 1.0 + _rand(rng, dm, scale=0.05)
        w[f"{lp}self_attn.q_proj.weight"] = _rand(rng, nh * dk, dm)
        w[f"{lp}self_attn.k_proj.weight"] = _rand(rng, nkv * dk, dm)
        w[f"{lp}self_attn.v_proj.weight"] = _rand(rng, nkv * dk, dm)
        w[f"{lp}self_attn.o_proj.weight"] = _rand(rng, dm, nh * dk)
        if qkv_bias:
            w[f"{lp}self_attn.q_proj.bias"] = _rand(rng, nh * dk, scale=0.05)
            w[f"{lp}self_attn.k_proj.bias"] = _rand(rng, nkv * dk, scale=0.05)
            w[f"{lp}self_attn.v_proj.bias"] = _rand(rng, nkv * dk, scale=0.05)
        w[f"{lp}post_attention_layernorm.weight"] = 1.0 + _rand(rng, dm, scale=0.05)
        w[f"{lp}mlp.gate_proj.weight"] = _rand(rng, dh, dm)
        w[f"{lp}mlp.up_proj.weight"] = _rand(rng, dh, dm)
        w[f"{lp}mlp.down_proj.weight"] = _rand(rng, dm, dh)

    hf_dir = tmp_path / "hf_llama"
    hf_dir.mkdir()
    (hf_dir / "config.json").write_text(json.dumps(cfg))
    save_safetensors_file(hf_dir / "model.safetensors", w, bf16=bf16)

    res = ingest_model(hf_dir, tmp_path / "out_llama", seq_len=seq_len)
    assert res.dims["tied_embeddings"] is tie
    with np.load(res.npz_path, allow_pickle=False) as z:
        assert ("p::out0.Wo" not in z.files) is tie
    toks = rng.integers(0, v, size=(seq_len,), dtype=np.int32)
    loaded_w = load_safetensors(hf_dir)
    ref = ref_llama_or_gemma_forward(cfg, loaded_w, toks, gemma=False)

    cpu_logits = _run_sel2metal(res.sel_path, res.npz_path, "cpu", {"Toks": toks}, tmp_path)
    assert np.max(np.abs(cpu_logits - ref)) < 5e-6
    if "metal-f32" in BACKENDS:
        gpu_logits = _run_sel2metal(res.sel_path, res.npz_path, "metal-f32", {"Toks": toks}, tmp_path)
        assert np.max(np.abs(gpu_logits - ref)) < 5e-5


def test_gemma_geglu_and_unit_rmsnorm(tmp_path: Path) -> None:
    rng = np.random.default_rng(404)
    dm, nh, nkv, dk, dh, nl, v, seq_len = 24, 4, 2, 6, 48, 2, 40, 8
    cfg = {
        "model_type": "gemma",
        "hidden_size": dm,
        "num_attention_heads": nh,
        "num_key_value_heads": nkv,
        "head_dim": dk,
        "intermediate_size": dh,
        "num_hidden_layers": nl,
        "vocab_size": v,
        "rms_norm_eps": 1e-6,
        "tie_word_embeddings": True,
    }
    w: Dict[str, np.ndarray] = {
        "model.embed_tokens.weight": _rand(rng, v, dm),
        "model.norm.weight": _rand(rng, dm, scale=0.05),
    }
    for l in range(nl):
        lp = f"model.layers.{l}."
        w[f"{lp}input_layernorm.weight"] = _rand(rng, dm, scale=0.05)
        w[f"{lp}self_attn.q_proj.weight"] = _rand(rng, nh * dk, dm)
        w[f"{lp}self_attn.k_proj.weight"] = _rand(rng, nkv * dk, dm)
        w[f"{lp}self_attn.v_proj.weight"] = _rand(rng, nkv * dk, dm)
        w[f"{lp}self_attn.o_proj.weight"] = _rand(rng, dm, nh * dk)
        w[f"{lp}post_attention_layernorm.weight"] = _rand(rng, dm, scale=0.05)
        w[f"{lp}mlp.gate_proj.weight"] = _rand(rng, dh, dm)
        w[f"{lp}mlp.up_proj.weight"] = _rand(rng, dh, dm)
        w[f"{lp}mlp.down_proj.weight"] = _rand(rng, dm, dh)

    hf_dir = tmp_path / "hf_gemma"
    hf_dir.mkdir()
    (hf_dir / "config.json").write_text(json.dumps(cfg))
    save_safetensors_file(hf_dir / "model.safetensors", w)

    res = ingest_model(hf_dir, tmp_path / "out_gemma", seq_len=seq_len)
    toks = rng.integers(0, v, size=(seq_len,), dtype=np.int32)
    ref = ref_llama_or_gemma_forward(cfg, load_safetensors(hf_dir), toks, gemma=True)

    cpu_logits = _run_sel2metal(res.sel_path, res.npz_path, "cpu", {"Toks": toks}, tmp_path)
    assert np.max(np.abs(cpu_logits - ref)) < 5e-6
    if "metal-f32" in BACKENDS:
        gpu_logits = _run_sel2metal(res.sel_path, res.npz_path, "metal-f32", {"Toks": toks}, tmp_path)
        assert np.max(np.abs(gpu_logits - ref)) < 5e-5


def test_visual_llm_end_to_end_image_and_tokens_cpu_and_metal(tmp_path: Path) -> None:
    rng = np.random.default_rng(505)
    img_size, patch_size, channels = 8, 4, 3  # 2x2 = 4 image patches of dim 48
    ni = (img_size // patch_size) ** 2
    dv, nhv, dhv, nvl = 16, 2, 32, 2
    dm, dmp, nh, nkv, dk, dh, nl, v, nt = 24, 32, 4, 2, 6, 48, 2, 44, 6

    cfg = {
        "model_type": "llava",
        "projector_hidden_size": dmp,
        "vision_config": {
            "hidden_size": dv,
            "num_attention_heads": nhv,
            "intermediate_size": dhv,
            "num_hidden_layers": nvl,
            "image_size": img_size,
            "patch_size": patch_size,
            "num_channels": channels,
            "layer_norm_eps": 1e-6,
        },
        "text_config": {
            "hidden_size": dm,
            "num_attention_heads": nh,
            "num_key_value_heads": nkv,
            "head_dim": dk,
            "intermediate_size": dh,
            "num_hidden_layers": nl,
            "vocab_size": v,
            "rms_norm_eps": 1e-5,
            "rope_theta": 10000.0,
        },
    }

    w: Dict[str, np.ndarray] = {
        "vision_tower.vision_model.embeddings.patch_embedding.weight": _rand(rng, dv, channels, patch_size, patch_size),
        "vision_tower.vision_model.embeddings.patch_embedding.bias": _rand(rng, dv, scale=0.05),
        "vision_tower.vision_model.embeddings.position_embedding.weight": _rand(rng, ni, dv),
        "vision_tower.vision_model.post_layernorm.weight": 1.0 + _rand(rng, dv, scale=0.05),
        "vision_tower.vision_model.post_layernorm.bias": _rand(rng, dv, scale=0.05),
        "multi_modal_projector.linear_1.weight": _rand(rng, dmp, dv),
        "multi_modal_projector.linear_1.bias": _rand(rng, dmp, scale=0.05),
        "multi_modal_projector.linear_2.weight": _rand(rng, dm, dmp),
        "multi_modal_projector.linear_2.bias": _rand(rng, dm, scale=0.05),
        "language_model.model.embed_tokens.weight": _rand(rng, v, dm),
        "language_model.model.norm.weight": 1.0 + _rand(rng, dm, scale=0.05),
        "language_model.lm_head.weight": _rand(rng, v, dm),
    }
    for l in range(nvl):
        lp = f"vision_tower.vision_model.encoder.layers.{l}."
        w[f"{lp}layer_norm1.weight"] = 1.0 + _rand(rng, dv, scale=0.05)
        w[f"{lp}layer_norm1.bias"] = _rand(rng, dv, scale=0.05)
        w[f"{lp}self_attn.q_proj.weight"] = _rand(rng, dv, dv)
        w[f"{lp}self_attn.q_proj.bias"] = _rand(rng, dv, scale=0.05)
        w[f"{lp}self_attn.k_proj.weight"] = _rand(rng, dv, dv)
        w[f"{lp}self_attn.k_proj.bias"] = _rand(rng, dv, scale=0.05)
        w[f"{lp}self_attn.v_proj.weight"] = _rand(rng, dv, dv)
        w[f"{lp}self_attn.v_proj.bias"] = _rand(rng, dv, scale=0.05)
        w[f"{lp}self_attn.out_proj.weight"] = _rand(rng, dv, dv)
        w[f"{lp}self_attn.out_proj.bias"] = _rand(rng, dv, scale=0.05)
        w[f"{lp}layer_norm2.weight"] = 1.0 + _rand(rng, dv, scale=0.05)
        w[f"{lp}layer_norm2.bias"] = _rand(rng, dv, scale=0.05)
        w[f"{lp}mlp.fc1.weight"] = _rand(rng, dhv, dv)
        w[f"{lp}mlp.fc1.bias"] = _rand(rng, dhv, scale=0.05)
        w[f"{lp}mlp.fc2.weight"] = _rand(rng, dv, dhv)
        w[f"{lp}mlp.fc2.bias"] = _rand(rng, dv, scale=0.05)

    for l in range(nl):
        lp = f"language_model.model.layers.{l}."
        w[f"{lp}input_layernorm.weight"] = 1.0 + _rand(rng, dm, scale=0.05)
        w[f"{lp}self_attn.q_proj.weight"] = _rand(rng, nh * dk, dm)
        w[f"{lp}self_attn.k_proj.weight"] = _rand(rng, nkv * dk, dm)
        w[f"{lp}self_attn.v_proj.weight"] = _rand(rng, nkv * dk, dm)
        w[f"{lp}self_attn.o_proj.weight"] = _rand(rng, dm, nh * dk)
        w[f"{lp}post_attention_layernorm.weight"] = 1.0 + _rand(rng, dm, scale=0.05)
        w[f"{lp}mlp.gate_proj.weight"] = _rand(rng, dh, dm)
        w[f"{lp}mlp.up_proj.weight"] = _rand(rng, dh, dm)
        w[f"{lp}mlp.down_proj.weight"] = _rand(rng, dm, dh)

    hf_dir = tmp_path / "hf_vlm"
    hf_dir.mkdir()
    (hf_dir / "config.json").write_text(json.dumps(cfg))
    save_safetensors_file(hf_dir / "model.safetensors", w, bf16=True)

    res = ingest_model(hf_dir, tmp_path / "out_vlm", seq_len=nt)
    rgb_img = rng.uniform(-1.0, 1.0, size=(img_size, img_size, channels)).astype(np.float32)
    text_toks = rng.integers(0, v, size=(nt,), dtype=np.int32)
    # Pad image slot positions with 0 in Toks; Iv selects vision features for 0..NI-1 and It selects Em[Toks] for NI..L-1
    full_toks = np.concatenate([np.zeros((ni,), dtype=np.int32), text_toks])
    patches = patchify_image(rgb_img, patch_size=patch_size)

    ref = ref_vlm_forward(cfg, load_safetensors(hf_dir), rgb_img, text_toks)
    cpu_logits = _run_sel2metal(res.sel_path, res.npz_path, "cpu", {"Patches": patches, "Toks": full_toks}, tmp_path)
    assert cpu_logits.shape == (ni + nt, v)
    assert np.max(np.abs(cpu_logits - ref)) < 5e-6
    if "metal-f32" in BACKENDS:
        gpu_logits = _run_sel2metal(res.sel_path, res.npz_path, "metal-f32", {"Patches": patches, "Toks": full_toks}, tmp_path)
        assert np.max(np.abs(gpu_logits - ref)) < 5e-5


@pytest.mark.parametrize("tie", [False, True])
def test_smolvlm_idefics3_pixel_shuffle_cpu_and_metal(tmp_path: Path, tie: bool) -> None:
    rng = np.random.default_rng(606 if not tie else 707)
    img_size, patch_size, channels, sf = 16, 4, 3, 2  # 4x4=16 patches -> 2x2=4 shuffled visual tokens!
    ni = (img_size // patch_size) ** 2
    nv = ni // (sf * sf)
    dv, nhv, dhv, nvl = 16, 2, 32, 2
    # Mirror SmolVLM-256M ratios (NH=6, NKV=2 -> NG=3, rope_theta=100000, both untied and tied lm_head)
    dm, nh, nkv, dk, dh, nl, v, nt = 24, 6, 2, 4, 48, 2, 42, 5

    cfg = {
        "architectures": ["Idefics3ForConditionalGeneration"],
        "model_type": "idefics3",
        "scale_factor": sf,
        "tie_word_embeddings": tie,
        "vision_config": {
            "hidden_size": dv,
            "num_attention_heads": nhv,
            "intermediate_size": dhv,
            "num_hidden_layers": nvl,
            "image_size": img_size,
            "patch_size": patch_size,
            "num_channels": channels,
            "hidden_act": "gelu_pytorch_tanh",
            "layer_norm_eps": 1e-6,
        },
        "text_config": {
            "hidden_size": dm,
            "num_attention_heads": nh,
            "num_key_value_heads": nkv,
            "head_dim": dk,
            "intermediate_size": dh,
            "num_hidden_layers": nl,
            "vocab_size": v,
            "rms_norm_eps": 1e-5,
            "rope_theta": 100000.0,
            "tie_word_embeddings": tie,
        },
    }

    w: Dict[str, np.ndarray] = {
        "model.vision_model.embeddings.patch_embedding.weight": _rand(rng, dv, channels, patch_size, patch_size),
        "model.vision_model.embeddings.patch_embedding.bias": _rand(rng, dv, scale=0.05),
        "model.vision_model.embeddings.position_embedding.weight": _rand(rng, ni, dv),
        "model.vision_model.post_layernorm.weight": 1.0 + _rand(rng, dv, scale=0.05),
        "model.vision_model.post_layernorm.bias": _rand(rng, dv, scale=0.05),
        "model.connector.modality_projection.proj.weight": _rand(rng, dm, (sf * sf) * dv),
        "model.text_model.embed_tokens.weight": _rand(rng, v, dm),
        "model.text_model.norm.weight": 1.0 + _rand(rng, dm, scale=0.05),
    }
    if not tie:
        w["lm_head.weight"] = _rand(rng, v, dm)
    for l in range(nvl):
        lp = f"model.vision_model.encoder.layers.{l}."
        w[f"{lp}layer_norm1.weight"] = 1.0 + _rand(rng, dv, scale=0.05)
        w[f"{lp}layer_norm1.bias"] = _rand(rng, dv, scale=0.05)
        w[f"{lp}self_attn.q_proj.weight"] = _rand(rng, dv, dv)
        w[f"{lp}self_attn.q_proj.bias"] = _rand(rng, dv, scale=0.05)
        w[f"{lp}self_attn.k_proj.weight"] = _rand(rng, dv, dv)
        w[f"{lp}self_attn.k_proj.bias"] = _rand(rng, dv, scale=0.05)
        w[f"{lp}self_attn.v_proj.weight"] = _rand(rng, dv, dv)
        w[f"{lp}self_attn.v_proj.bias"] = _rand(rng, dv, scale=0.05)
        w[f"{lp}self_attn.out_proj.weight"] = _rand(rng, dv, dv)
        w[f"{lp}self_attn.out_proj.bias"] = _rand(rng, dv, scale=0.05)
        w[f"{lp}layer_norm2.weight"] = 1.0 + _rand(rng, dv, scale=0.05)
        w[f"{lp}layer_norm2.bias"] = _rand(rng, dv, scale=0.05)
        w[f"{lp}mlp.fc1.weight"] = _rand(rng, dhv, dv)
        w[f"{lp}mlp.fc1.bias"] = _rand(rng, dhv, scale=0.05)
        w[f"{lp}mlp.fc2.weight"] = _rand(rng, dv, dhv)
        w[f"{lp}mlp.fc2.bias"] = _rand(rng, dv, scale=0.05)

    for l in range(nl):
        lp = f"model.text_model.layers.{l}."
        w[f"{lp}input_layernorm.weight"] = 1.0 + _rand(rng, dm, scale=0.05)
        w[f"{lp}self_attn.q_proj.weight"] = _rand(rng, nh * dk, dm)
        w[f"{lp}self_attn.k_proj.weight"] = _rand(rng, nkv * dk, dm)
        w[f"{lp}self_attn.v_proj.weight"] = _rand(rng, nkv * dk, dm)
        w[f"{lp}self_attn.o_proj.weight"] = _rand(rng, dm, nh * dk)
        w[f"{lp}post_attention_layernorm.weight"] = 1.0 + _rand(rng, dm, scale=0.05)
        w[f"{lp}mlp.gate_proj.weight"] = _rand(rng, dh, dm)
        w[f"{lp}mlp.up_proj.weight"] = _rand(rng, dh, dm)
        w[f"{lp}mlp.down_proj.weight"] = _rand(rng, dm, dh)

    hf_dir = tmp_path / "hf_smolvlm"
    hf_dir.mkdir()
    (hf_dir / "config.json").write_text(json.dumps(cfg))
    save_safetensors_file(hf_dir / "model.safetensors", w, bf16=True)

    res = ingest_model(hf_dir, tmp_path / "out_smolvlm", seq_len=nt)
    assert res.family == "smolvlm"
    assert res.dims["tied_embeddings"] is tie
    with np.load(res.npz_path, allow_pickle=False) as z:
        assert ("p::l_out0.Wo" not in z.files) is tie

    rgb_img = rng.uniform(-1.0, 1.0, size=(img_size, img_size, channels)).astype(np.float32)
    text_toks = rng.integers(0, v, size=(nt,), dtype=np.int32)
    full_toks = np.concatenate([np.zeros((nv,), dtype=np.int32), text_toks])
    patches = patchify_image(rgb_img, patch_size=patch_size)

    ref = ref_smolvlm_forward(cfg, load_safetensors(hf_dir), rgb_img, text_toks)
    cpu_logits = _run_sel2metal(res.sel_path, res.npz_path, "cpu", {"Patches": patches, "Toks": full_toks}, tmp_path)
    assert cpu_logits.shape == (nv + nt, v)
    assert np.max(np.abs(cpu_logits - ref)) < 5e-6
    if "metal-f32" in BACKENDS:
        gpu_logits = _run_sel2metal(res.sel_path, res.npz_path, "metal-f32", {"Patches": patches, "Toks": full_toks}, tmp_path)
        assert np.max(np.abs(gpu_logits - ref)) < 5e-5


def test_direct_safetensors_mmap_loading_in_sel2metal(tmp_path: Path) -> None:
    """Verify sel2metal natively mmaps F32 & BF16 .safetensors emitted by hf2sel without .npz."""
    rng = np.random.default_rng(808)
    dm, nh, nkv, dk, dh, nl, v, seq_len = 32, 4, 2, 8, 64, 2, 48, 12
    cfg = {
        "model_type": "llama",
        "hidden_size": dm,
        "num_attention_heads": nh,
        "num_key_value_heads": nkv,
        "intermediate_size": dh,
        "num_hidden_layers": nl,
        "vocab_size": v,
        "rms_norm_eps": 1e-5,
        "rope_theta": 10000.0,
        "tie_word_embeddings": True,
    }
    w: Dict[str, np.ndarray] = {
        "model.embed_tokens.weight": _rand(rng, v, dm),
        "model.norm.weight": 1.0 + _rand(rng, dm, scale=0.05),
    }
    for l in range(nl):
        lp = f"model.layers.{l}."
        w[f"{lp}input_layernorm.weight"] = 1.0 + _rand(rng, dm, scale=0.05)
        w[f"{lp}self_attn.q_proj.weight"] = _rand(rng, nh * dk, dm)
        w[f"{lp}self_attn.k_proj.weight"] = _rand(rng, nkv * dk, dm)
        w[f"{lp}self_attn.v_proj.weight"] = _rand(rng, nkv * dk, dm)
        w[f"{lp}self_attn.o_proj.weight"] = _rand(rng, dm, nh * dk)
        w[f"{lp}post_attention_layernorm.weight"] = 1.0 + _rand(rng, dm, scale=0.05)
        w[f"{lp}mlp.gate_proj.weight"] = _rand(rng, dh, dm)
        w[f"{lp}mlp.up_proj.weight"] = _rand(rng, dh, dm)
        w[f"{lp}mlp.down_proj.weight"] = _rand(rng, dm, dh)

    hf_dir = tmp_path / "hf_st"
    hf_dir.mkdir()
    (hf_dir / "config.json").write_text(json.dumps(cfg))
    save_safetensors_file(hf_dir / "model.safetensors", w)

    res = ingest_model(hf_dir, tmp_path / "out_st", seq_len=seq_len, emit_npz=False, emit_safetensors=True)
    assert res.safetensors_path is not None and res.safetensors_path.is_file()
    assert not (tmp_path / "out_st" / "tensors.npz").exists()

    toks = rng.integers(0, v, size=(seq_len,), dtype=np.int32)
    payload = load_safetensors(res.safetensors_path)
    payload["Toks"] = toks
    run_st = tmp_path / "run_in.safetensors"
    save_safetensors_file(run_st, payload)

    ref = ref_llama_or_gemma_forward(cfg, load_safetensors(hf_dir), toks, gemma=False)
    for backend, tol in [("cpu", 5e-6)] + ([("metal-f32", 5e-5)] if "metal-f32" in BACKENDS else []):
        out_npz = tmp_path / f"st_out_{backend}.npz"
        proc = subprocess.run(
            [str(SEL2METAL), "run", str(res.sel_path), "logits", "--data", str(run_st), "--backend", backend, "--out", str(out_npz)],
            capture_output=True,
            text=True,
        )
        assert proc.returncode == 0, f"sel2metal --data .safetensors failed ({backend}):\n{proc.stderr}"
        with np.load(out_npz, allow_pickle=False) as z:
            got = np.asarray(z["logits"], dtype=np.float64)
        assert np.max(np.abs(got - ref)) < tol
