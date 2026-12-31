"""Regression tests for confirmed hf2sel conversion, codec, and template bugs."""

from __future__ import annotations

import json
import math
import struct
from pathlib import Path

import numpy as np
import pytest

from hf2sel import ingest_model, load_safetensors
from hf2sel.ingest import build_rope_tables, detect_family, load_safetensors_file, save_safetensors_file
from tests.reference_hf import ref_gpt2_forward, ref_llama_or_gemma_forward
from tests.test_hf2sel import SEL2METAL, _rand, _run_sel2metal


def _write_hf_dir(path: Path, cfg: dict, weights: dict, *, bf16: bool = False) -> Path:
    path.mkdir(parents=True, exist_ok=True)
    (path / "config.json").write_text(json.dumps(cfg))
    save_safetensors_file(path / "model.safetensors", weights, bf16=bf16)
    return path


def _gpt2_conv_fixture(rng: np.random.Generator, *, dm=8, nh=2, dh=16, nl=1, v=12, max_p=16):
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
    w = {
        "transformer.wte.weight": _rand(rng, v, dm),
        "transformer.wpe.weight": _rand(rng, max_p, dm),
        "transformer.ln_f.weight": 1.0 + _rand(rng, dm, scale=0.05),
        "transformer.ln_f.bias": _rand(rng, dm, scale=0.05),
    }
    for l in range(nl):
        p = f"transformer.h.{l}."
        w[f"{p}ln_1.weight"] = 1.0 + _rand(rng, dm, scale=0.05)
        w[f"{p}ln_1.bias"] = _rand(rng, dm, scale=0.05)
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
    return cfg, w


def _transpose_gpt2_projections(weights: dict) -> dict:
    out = {}
    for k, arr in weights.items():
        if k.endswith(".weight") and arr.ndim == 2 and "ln_" not in k and "wte" not in k and "wpe" not in k:
            out[k] = np.ascontiguousarray(arr.T)
        else:
            out[k] = arr
    return out


def test_gpt2_linear_layout_matches_conv1d_logits(tmp_path: Path) -> None:
    rng = np.random.default_rng(11)
    seq_len = 5
    cfg, w_conv = _gpt2_conv_fixture(rng)
    w_lin = _transpose_gpt2_projections(w_conv)
    conv_dir = _write_hf_dir(tmp_path / "conv", cfg, w_conv)
    lin_dir = _write_hf_dir(tmp_path / "lin", cfg, w_lin)
    res_conv = ingest_model(conv_dir, tmp_path / "out_conv", seq_len=seq_len)
    res_lin = ingest_model(lin_dir, tmp_path / "out_lin", seq_len=seq_len)
    with np.load(res_conv.npz_path) as zc, np.load(res_lin.npz_path) as zl:
        assert np.allclose(zc["p::attn0.Wo"], zl["p::attn0.Wo"])
        assert np.allclose(zc["p::attn0.Wq"], zl["p::attn0.Wq"])
        assert np.allclose(zc["p::ffn0.W1"], zl["p::ffn0.W1"])
    toks = rng.integers(0, cfg["vocab_size"], size=(seq_len,), dtype=np.int32)
    ref = ref_gpt2_forward(cfg, w_conv, toks)
    cpu_lin = _run_sel2metal(res_lin.sel_path, res_lin.npz_path, "cpu", {"Toks": toks}, tmp_path)
    assert np.max(np.abs(cpu_lin - ref)) < 1e-11


def test_gpt2_gelu_new_matches_tanh_reference(tmp_path: Path) -> None:
    rng = np.random.default_rng(12)
    seq_len = 6
    cfg, weights = _gpt2_conv_fixture(rng, dm=12, nh=3, dh=32, nl=2, v=20, max_p=16)
    hf_dir = _write_hf_dir(tmp_path / "gpt2", cfg, weights)
    res = ingest_model(hf_dir, tmp_path / "out", seq_len=seq_len)
    sel = res.sel_path.read_text()
    assert "tanh(sqrt(2.0 / pi)" in sel
    assert "erf(" not in sel
    toks = rng.integers(0, cfg["vocab_size"], size=(seq_len,), dtype=np.int32)
    ref = ref_gpt2_forward(cfg, weights, toks)
    cpu = _run_sel2metal(res.sel_path, res.npz_path, "cpu", {"Toks": toks}, tmp_path)
    assert np.max(np.abs(cpu - ref)) < 1e-11


def test_gpt2_erf_activation_still_supported(tmp_path: Path) -> None:
    rng = np.random.default_rng(13)
    seq_len = 5
    cfg, weights = _gpt2_conv_fixture(rng)
    cfg["activation_function"] = "gelu"
    hf_dir = _write_hf_dir(tmp_path / "gpt2_erf", cfg, weights)
    res = ingest_model(hf_dir, tmp_path / "out", seq_len=seq_len)
    assert "erf(" in res.sel_path.read_text()
    toks = rng.integers(0, cfg["vocab_size"], size=(seq_len,), dtype=np.int32)
    ref = ref_gpt2_forward(cfg, weights, toks)
    cpu = _run_sel2metal(res.sel_path, res.npz_path, "cpu", {"Toks": toks}, tmp_path)
    assert np.max(np.abs(cpu - ref)) < 1e-11


def test_gemma_uses_tanh_gelu(tmp_path: Path) -> None:
    rng = np.random.default_rng(14)
    dm, nh, nkv, dk, dh, nl, v, seq_len = 16, 4, 2, 4, 32, 1, 18, 5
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
        "hidden_act": "gelu",
    }
    w = {
        "model.embed_tokens.weight": _rand(rng, v, dm),
        "model.norm.weight": _rand(rng, dm, scale=0.05),
        "model.layers.0.input_layernorm.weight": _rand(rng, dm, scale=0.05),
        "model.layers.0.self_attn.q_proj.weight": _rand(rng, nh * dk, dm),
        "model.layers.0.self_attn.k_proj.weight": _rand(rng, nkv * dk, dm),
        "model.layers.0.self_attn.v_proj.weight": _rand(rng, nkv * dk, dm),
        "model.layers.0.self_attn.o_proj.weight": _rand(rng, dm, nh * dk),
        "model.layers.0.post_attention_layernorm.weight": _rand(rng, dm, scale=0.05),
        "model.layers.0.mlp.gate_proj.weight": _rand(rng, dh, dm),
        "model.layers.0.mlp.up_proj.weight": _rand(rng, dh, dm),
        "model.layers.0.mlp.down_proj.weight": _rand(rng, dm, dh),
    }
    hf_dir = _write_hf_dir(tmp_path / "gemma", cfg, w)
    res = ingest_model(hf_dir, tmp_path / "out", seq_len=seq_len)
    assert "tanh(sqrt(2.0 / pi)" in res.sel_path.read_text()
    toks = rng.integers(0, v, size=(seq_len,), dtype=np.int32)
    ref = ref_llama_or_gemma_forward(cfg, w, toks, gemma=True)
    cpu = _run_sel2metal(res.sel_path, res.npz_path, "cpu", {"Toks": toks}, tmp_path)
    assert np.max(np.abs(cpu - ref)) < 5e-6


def _llama_fixture(rng: np.random.Generator, cfg_extra: dict | None = None):
    dm, nh, nkv, dk, dh, nl, v = 16, 4, 2, 4, 32, 1, 20
    cfg = {
        "model_type": "llama",
        "hidden_size": dm,
        "num_attention_heads": nh,
        "num_key_value_heads": nkv,
        "head_dim": dk,
        "intermediate_size": dh,
        "num_hidden_layers": nl,
        "vocab_size": v,
        "rms_norm_eps": 1e-5,
        "rope_theta": 500000.0,
        "tie_word_embeddings": True,
    }
    if cfg_extra:
        cfg.update(cfg_extra)
    w = {
        "model.embed_tokens.weight": _rand(rng, v, dm),
        "model.norm.weight": 1.0 + _rand(rng, dm, scale=0.05),
        "model.layers.0.input_layernorm.weight": 1.0 + _rand(rng, dm, scale=0.05),
        "model.layers.0.self_attn.q_proj.weight": _rand(rng, nh * dk, dm),
        "model.layers.0.self_attn.k_proj.weight": _rand(rng, nkv * dk, dm),
        "model.layers.0.self_attn.v_proj.weight": _rand(rng, nkv * dk, dm),
        "model.layers.0.self_attn.o_proj.weight": _rand(rng, dm, nh * dk),
        "model.layers.0.post_attention_layernorm.weight": 1.0 + _rand(rng, dm, scale=0.05),
        "model.layers.0.mlp.gate_proj.weight": _rand(rng, dh, dm),
        "model.layers.0.mlp.up_proj.weight": _rand(rng, dh, dm),
        "model.layers.0.mlp.down_proj.weight": _rand(rng, dm, dh),
    }
    return cfg, w


def test_llama3_rope_scaling_changes_tables_and_logits(tmp_path: Path) -> None:
    rng = np.random.default_rng(15)
    seq_len = 8
    scaling = {
        "factor": 32.0,
        "high_freq_factor": 4.0,
        "low_freq_factor": 1.0,
        "original_max_position_embeddings": 8192,
        "rope_type": "llama3",
    }
    cfg, weights = _llama_fixture(rng, {"rope_scaling": scaling})
    hf_dir = _write_hf_dir(tmp_path / "llama3", cfg, weights)
    res = ingest_model(hf_dir, tmp_path / "out", seq_len=seq_len)
    plain_cos, _, _ = build_rope_tables(seq_len, cfg["head_dim"], theta=cfg["rope_theta"])
    scaled_cos, _, _ = build_rope_tables(seq_len, cfg["head_dim"], theta=cfg["rope_theta"], rope_scaling=scaling)
    assert not np.allclose(plain_cos, scaled_cos)
    with np.load(res.npz_path) as z:
        assert np.allclose(z["Cos"], scaled_cos)
    toks = rng.integers(0, cfg["vocab_size"], size=(seq_len,), dtype=np.int32)
    ref = ref_llama_or_gemma_forward(cfg, weights, toks, gemma=False)
    cpu = _run_sel2metal(res.sel_path, res.npz_path, "cpu", {"Toks": toks}, tmp_path)
    assert np.max(np.abs(cpu - ref)) < 5e-6


def test_unsupported_rope_scaling_raises(tmp_path: Path) -> None:
    rng = np.random.default_rng(16)
    cfg, weights = _llama_fixture(rng, {"rope_scaling": {"rope_type": "yarn", "factor": 8.0}})
    hf_dir = _write_hf_dir(tmp_path / "yarn", cfg, weights)
    with pytest.raises(ValueError, match="Unsupported RoPE scaling"):
        ingest_model(hf_dir, tmp_path / "out", seq_len=4)


def test_sliding_window_masks_far_keys(tmp_path: Path) -> None:
    rng = np.random.default_rng(17)
    seq_len = 6
    cfg, weights = _llama_fixture(rng, {"model_type": "mistral", "sliding_window": 2})
    hf_dir = _write_hf_dir(tmp_path / "mistral", cfg, weights)
    res = ingest_model(hf_dir, tmp_path / "out", seq_len=seq_len)
    with np.load(res.npz_path) as z:
        assert float(z["WIN"]) == 2.0
    toks = rng.integers(0, cfg["vocab_size"], size=(seq_len,), dtype=np.int32)
    ref = ref_llama_or_gemma_forward(cfg, weights, toks, gemma=False)
    cpu = _run_sel2metal(res.sel_path, res.npz_path, "cpu", {"Toks": toks}, tmp_path)
    assert np.max(np.abs(cpu - ref)) < 5e-6
    cfg_full = dict(cfg)
    cfg_full.pop("sliding_window")
    ref_full = ref_llama_or_gemma_forward(cfg_full, weights, toks, gemma=False)
    assert np.max(np.abs(ref - ref_full)) > 1e-4


@pytest.mark.parametrize(
    "cfg, match",
    [
        ({"model_type": "gemma2", "architectures": ["Gemma2ForCausalLM"]}, "Gemma 2"),
        ({"model_type": "qwen3", "architectures": ["Qwen3ForCausalLM"]}, "Qwen3"),
        ({"model_type": "paligemma", "architectures": ["PaliGemmaForConditionalGeneration"], "vision_config": {}}, "PaliGemma"),
        ({"model_type": "qwen2_vl", "architectures": ["Qwen2VLForConditionalGeneration"], "vision_config": {}}, "Qwen2-VL"),
    ],
)
def test_unsupported_families_are_rejected(cfg: dict, match: str) -> None:
    with pytest.raises(ValueError, match=match):
        detect_family(cfg)


def test_clip_llava_checkpoint_is_rejected(tmp_path: Path) -> None:
    rng = np.random.default_rng(18)
    img, patch, dv, ni = 8, 4, 6, 4
    cfg = {
        "model_type": "llava",
        "vision_feature_layer": -2,
        "vision_feature_select_strategy": "default",
        "vision_config": {
            "model_type": "clip_vision_model",
            "hidden_size": dv,
            "num_attention_heads": 2,
            "intermediate_size": 12,
            "num_hidden_layers": 1,
            "image_size": img,
            "patch_size": patch,
        },
        "text_config": {
            "hidden_size": 8,
            "num_attention_heads": 2,
            "num_key_value_heads": 2,
            "intermediate_size": 16,
            "num_hidden_layers": 1,
            "vocab_size": 10,
        },
    }
    w = {
        "vision_tower.vision_model.embeddings.class_embedding": _rand(rng, dv),
        "vision_tower.vision_model.embeddings.position_embedding.weight": _rand(rng, ni + 1, dv),
    }
    hf_dir = _write_hf_dir(tmp_path / "llava", cfg, w)
    with pytest.raises(ValueError, match="CLIP-style LLaVA|CLIP"):
        ingest_model(hf_dir, tmp_path / "out", seq_len=3)


def test_safetensors_rejects_out_of_range_offsets(tmp_path: Path) -> None:
    hdr = {"w": {"dtype": "F32", "shape": [2], "data_offsets": [0, 800]}}
    hdr_bytes = json.dumps(hdr, separators=(",", ":")).encode("utf-8")
    hdr_bytes += b" " * ((8 - (len(hdr_bytes) % 8)) % 8)
    blob = struct.pack("<Q", len(hdr_bytes)) + hdr_bytes + np.array([1.5, -2.5], dtype="<f4").tobytes()
    path = tmp_path / "oob.safetensors"
    path.write_bytes(blob)
    with pytest.raises(ValueError, match="outside"):
        load_safetensors_file(path)


def test_safetensors_rejects_shape_byte_mismatch(tmp_path: Path) -> None:
    hdr = {"w": {"dtype": "F32", "shape": [4], "data_offsets": [0, 8]}}
    hdr_bytes = json.dumps(hdr, separators=(",", ":")).encode("utf-8")
    hdr_bytes += b" " * ((8 - (len(hdr_bytes) % 8)) % 8)
    blob = struct.pack("<Q", len(hdr_bytes)) + hdr_bytes + np.array([1.0, 2.0], dtype="<f4").tobytes()
    path = tmp_path / "short.safetensors"
    path.write_bytes(blob)
    with pytest.raises(ValueError, match="does not match"):
        load_safetensors_file(path)


def test_next_token_loss_is_rendered(tmp_path: Path) -> None:
    rng = np.random.default_rng(19)
    cfg, weights = _gpt2_conv_fixture(rng)
    hf_dir = _write_hf_dir(tmp_path / "gpt2", cfg, weights)
    res = ingest_model(hf_dir, tmp_path / "out", seq_len=5)
    sel = res.sel_path.read_text()
    assert "Toks[i+1]" in sel
    assert "xent(net(Toks)[i], Toks[i])" not in sel
    toks = np.array([1, 2, 3, 4, 5], dtype=np.int32)
    logits = _run_sel2metal(res.sel_path, res.npz_path, "cpu", {"Toks": toks}, tmp_path)

    def ce_mean(pred, labels):
        x = pred - pred.max(axis=-1, keepdims=True)
        logp = x - np.log(np.exp(x).sum(axis=-1, keepdims=True))
        return float(-np.mean(logp[np.arange(len(labels)), labels]))

    dbg = tmp_path / "ce.sel"
    dbg.write_text(sel + "\nce_next = +[i: 0..L-2] xent(net(Toks)[i], Toks[i+1]) / (L - 1)\n")
    with np.load(res.npz_path) as z:
        payload = {k: z[k] for k in z.files}
    payload["Toks"] = toks
    run_in = tmp_path / "ce_in.npz"
    run_out = tmp_path / "ce_out.npz"
    np.savez(run_in, **payload)
    import subprocess

    proc = subprocess.run(
        [str(SEL2METAL), "run", str(dbg), "ce_next", "--data", str(run_in), "--backend", "cpu", "--out", str(run_out)],
        capture_output=True,
        text=True,
    )
    assert proc.returncode == 0, proc.stderr
    with np.load(run_out) as z:
        got = float(np.asarray(z["ce_next"]).reshape(-1)[0])
    assert abs(got - ce_mean(logits[:-1], toks[1:])) < 1e-8
    assert abs(got - ce_mean(logits, toks)) > 1e-3


def test_gpt2_rejects_indivisible_heads(tmp_path: Path) -> None:
    rng = np.random.default_rng(20)
    cfg, weights = _gpt2_conv_fixture(rng)
    cfg["n_head"] = 3
    hf_dir = _write_hf_dir(tmp_path / "bad", cfg, weights)
    with pytest.raises(ValueError, match="divisible"):
        ingest_model(hf_dir, tmp_path / "out", seq_len=4)
