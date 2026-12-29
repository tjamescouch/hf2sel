"""Zero-PyTorch HuggingFace / safetensors -> (model.sel, tensors.npz) ingester."""

from __future__ import annotations

from dataclasses import dataclass
import json
from pathlib import Path
import shutil
import struct
from typing import Any, Dict, Iterable, Mapping, Optional, Tuple

import numpy as np

TEMPLATES_DIR = Path(__file__).resolve().parent / "templates"


@dataclass(frozen=True)
class IngestResult:
    family: str
    sel_path: Path
    npz_path: Path
    param_count: int
    dims: Dict[str, Any]
    safetensors_path: Optional[Path] = None


def _decode_safetensors_buffer(raw: memoryview, dtype_tag: str, shape: Tuple[int, ...]) -> np.ndarray:
    """Decode F64 / F32 / F16 / BF16 / I64 / I32 safetensors slices using pure NumPy (zero PyTorch)."""
    if dtype_tag == "F64":
        arr64 = np.frombuffer(raw, dtype="<f8").reshape(shape).copy()
        return arr64 if len(shape) == 0 else arr64.astype(np.float32)
    if dtype_tag == "F32":
        return np.frombuffer(raw, dtype="<f4").reshape(shape).copy()
    if dtype_tag == "F16":
        return np.frombuffer(raw, dtype="<f2").reshape(shape).astype(np.float32)
    if dtype_tag == "BF16":
        u16 = np.frombuffer(raw, dtype="<u2")
        u32 = u16.astype(np.uint32) << np.uint32(16)
        return u32.view(np.float32).reshape(shape).copy()
    if dtype_tag == "I64":
        return np.frombuffer(raw, dtype="<i8").reshape(shape).astype(np.int32)
    if dtype_tag == "I32":
        return np.frombuffer(raw, dtype="<i4").reshape(shape).copy()
    raise ValueError(f"Unsupported safetensors dtype '{dtype_tag}'")


def load_safetensors_file(path: Path) -> Dict[str, np.ndarray]:
    """Read a single `.safetensors` file without PyTorch or `safetensors` C-extensions."""
    blob = path.read_bytes()
    if len(blob) < 8:
        raise ValueError(f"{path}: truncated safetensors header")
    (hdr_len,) = struct.unpack("<Q", blob[:8])
    hdr_end = 8 + hdr_len
    if hdr_end > len(blob):
        raise ValueError(f"{path}: corrupt header length {hdr_len}")
    meta = json.loads(blob[8:hdr_end].decode("utf-8"))
    mv = memoryview(blob)[hdr_end:]
    out: Dict[str, np.ndarray] = {}
    for k, info in meta.items():
        if k == "__metadata__":
            continue
        start, end = info["data_offsets"]
        shape = tuple(int(d) for d in info["shape"])
        out[k] = _decode_safetensors_buffer(mv[start:end], str(info["dtype"]), shape)
    return out


def load_safetensors(model_dir_or_file: Path) -> Dict[str, np.ndarray]:
    """Load single or sharded `*.safetensors` from a file or model directory."""
    p = Path(model_dir_or_file)
    if p.is_file():
        return load_safetensors_file(p)
    idx_file = p / "model.safetensors.index.json"
    if idx_file.is_file():
        idx = json.loads(idx_file.read_text(encoding="utf-8"))
        shards = sorted(set(idx.get("weight_map", {}).values()))
        merged: Dict[str, np.ndarray] = {}
        for sh in shards:
            merged.update(load_safetensors_file(p / sh))
        return merged
    files = sorted(p.glob("*.safetensors"))
    if not files:
        raise FileNotFoundError(f"No *.safetensors found in {p}")
    merged = {}
    for f in files:
        merged.update(load_safetensors_file(f))
    return merged


def save_safetensors_file(path: Path, tensors: Mapping[str, np.ndarray], *, bf16: bool = False) -> None:
    """Write a `.safetensors` file (`F64` scalars, `I32`/`I64` indices, `F32`/`BF16` weights) directly consumable by `sel2metal --data`."""
    header: Dict[str, Any] = {}
    chunks = []
    offset = 0
    for k, arr in tensors.items():
        arr_np = np.asarray(arr)
        a = arr_np if arr_np.ndim == 0 else np.ascontiguousarray(arr_np)
        if np.issubdtype(a.dtype, np.signedinteger):
            if a.dtype == np.int64:
                raw = a.astype("<i8").tobytes()
                dtype_tag = "I64"
            else:
                raw = a.astype("<i4").tobytes()
                dtype_tag = "I32"
        elif np.issubdtype(a.dtype, np.unsignedinteger) or a.dtype == np.bool_:
            raw = a.astype(np.uint8).tobytes()
            dtype_tag = "U8"
        elif a.dtype == np.float64 and a.ndim == 0:
            raw = a.astype("<f8").tobytes()
            dtype_tag = "F64"
        elif bf16 and np.issubdtype(a.dtype, np.floating):
            f32 = a.astype(np.float32)
            # Round-to-nearest-even BF16 conversion
            u32 = f32.view(np.uint32)
            lsb = (u32 >> np.uint32(16)) & np.uint32(1)
            u16 = ((u32 + np.uint32(0x7FFF) + lsb) >> np.uint32(16)).astype("<u2")
            raw = u16.tobytes()
            dtype_tag = "BF16"
        else:
            f32 = a.astype("<f4")
            raw = f32.tobytes()
            dtype_tag = "F32"
        header[k] = {
            "dtype": dtype_tag,
            "shape": [int(d) for d in a.shape],
            "data_offsets": [offset, offset + len(raw)],
        }
        chunks.append(raw)
        offset += len(raw)
    hdr_bytes = json.dumps(header, separators=(",", ":")).encode("utf-8")
    pad = (8 - (len(hdr_bytes) % 8)) % 8
    if pad:
        hdr_bytes += b" " * pad
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("wb") as f:
        f.write(struct.pack("<Q", len(hdr_bytes)))
        f.write(hdr_bytes)
        for ch in chunks:
            f.write(ch)


def build_rope_tables(seq_len: int, head_dim: int, theta: float = 10000.0, dtype=np.float32) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Build half-split HuggingFace Llama/Qwen/Gemma RoPE `(Cos[L, DK], Sin[L, DK], Rot[DK, DK])`."""
    if head_dim % 2 != 0:
        raise ValueError(f"RoPE head_dim must be even, got {head_dim}")
    half = head_dim // 2
    inv_freq = 1.0 / (float(theta) ** (np.arange(0, head_dim, 2, dtype=np.float64) / float(head_dim)))
    pos = np.arange(seq_len, dtype=np.float64)[:, None]
    angles = pos * inv_freq[None, :]  # (L, half)
    ang_full = np.concatenate([angles, angles], axis=-1)  # (L, DK)
    cos = np.cos(ang_full).astype(dtype)
    sin = np.sin(ang_full).astype(dtype)
    rot = np.zeros((head_dim, head_dim), dtype=dtype)
    for k in range(half):
        rot[k, k + half] = -1.0
        rot[k + half, k] = 1.0
    return cos, sin, rot


def patchify_image(image_hwc: np.ndarray, patch_size: int) -> np.ndarray:
    """Convert an `(H, W, C)` float image into `(NI, C * P * P)` ViT/SigLIP patches matching Conv2d(C, DV, P, stride=P)."""
    arr = np.asarray(image_hwc, dtype=np.float32)
    if arr.ndim != 3:
        raise ValueError(f"Expected (H, W, C) image, got shape {arr.shape}")
    h, w, c = arr.shape
    p = int(patch_size)
    if h % p != 0 or w % p != 0:
        raise ValueError(f"Image ({h}, {w}) must be divisible by patch_size={p}")
    gh, gw = h // p, w // p
    # HF Conv2d patch weight has shape (DV, C, P, P); flattening patch in (C, P, P) order matches Wp.reshape(DV, C*P*P)!
    chw = np.transpose(arr, (2, 0, 1))  # (C, H, W)
    blocks = chw.reshape(c, gh, p, gw, p).transpose(1, 3, 0, 2, 4)  # (gh, gw, C, P, P)
    return np.ascontiguousarray(blocks.reshape(gh * gw, c * p * p), dtype=np.float32)


def _pick(weights: Mapping[str, np.ndarray], candidates: Iterable[str], *, required: bool = True) -> Optional[np.ndarray]:
    for c in candidates:
        if c in weights:
            return weights[c]
    if required:
        raise KeyError(f"Missing tensor; tried {list(candidates)}")
    return None


def _is_tied_embeddings(
    cfg: Mapping[str, Any],
    lm_head: Optional[np.ndarray],
    em: np.ndarray,
    *,
    top_tie: Optional[bool] = None,
) -> bool:
    """Determine whether `lm_head` shares storage with token embeddings `Em` (eliminating duplicate `Wo[V, DM]`)."""
    if lm_head is None:
        return True
    if "tie_word_embeddings" in cfg:
        if bool(cfg["tie_word_embeddings"]):
            return True
    elif top_tie is not None and bool(top_tie):
        return True
    return lm_head.shape == em.shape and np.array_equal(lm_head, em)


def _render_sel_template(family: str, *, tied: bool) -> str:
    """Render canonical `.sel` template with either tied `Em` output projection or untied `Wo[V, DM]`."""
    src = (TEMPLATES_DIR / f"{family}.sel").read_text(encoding="utf-8")
    if family == "gpt2":
        if tied:
            return src
        return src.replace(
            "out(dm) ? LnW[dm], LnB[dm] = map(\\x. ln(x, LnW, LnB, EPS))\n"
            "trunk = ((attn(DM, DK, NH) >> ffn(DM, DH)) ** NL) >> out(DM)\n"
            "embed(v, n, d) ? Em[v, d], P[n, d] = \\toks. map(\\x. Em x) (trunk h)\n"
            "  where h[i: 0..n-1] = Em[toks[i]] + P[i]\n\n"
            "net = embed(V, L, DM)",
            "embed(v, n, d) ? Em[v, d], P[n, d] = \\toks. y\n"
            "  where y[i: 0..n-1] = Em[toks[i]] + P[i]\n\n"
            "out(dm, v) ? LnW[dm], LnB[dm], Wo[v, dm] = map(\\x. Wo ln(x, LnW, LnB, EPS))\n\n"
            "net = embed(V, L, DM) >> ((attn(DM, DK, NH) >> ffn(DM, DH)) ** NL) >> out(DM, V)",
        )
    if family == "gemma":
        if tied:
            return src
        return src.replace(
            "out(dm) ? RmsW[dm] = map(\\x. rms(x, RmsW, EPS))\n"
            "trunk = ((attn(DM, DK, NKV, NG) >> ffn(DM, DH)) ** NL) >> out(DM)\n"
            "embed(v, d) ? Em[v, d] = \\toks. map(\\x. Em x) (trunk (sqrt(d) * Em[toks]))\n\n"
            "net = embed(V, DM)",
            "embed(v, d) ? Em[v, d] = \\toks. sqrt(d) * Em[toks]\n\n"
            "out(dm, v) ? RmsW[dm], Wo[v, dm] = map(\\x. Wo rms(x, RmsW, EPS))\n\n"
            "net = embed(V, DM) >> ((attn(DM, DK, NKV, NG) >> ffn(DM, DH)) ** NL) >> out(DM, V)",
        )
    if family == "llama":
        if not tied:
            return src
        s = src.replace("embed(v, d) ? Em[v, d] = \\toks. Em[toks]\n\n", "")
        return s.replace(
            "out(dm, v) ? RmsW[dm], Wo[v, dm] = map(\\x. Wo rms(x, RmsW, EPS))\n\n"
            "net = embed(V, DM) >> ((attn(DM, DK, NKV, NG) >> ffn(DM, DH)) ** NL) >> out(DM, V)",
            "out(dm) ? RmsW[dm] = map(\\x. rms(x, RmsW, EPS))\n"
            "trunk = ((attn(DM, DK, NKV, NG) >> ffn(DM, DH)) ** NL) >> out(DM)\n"
            "embed(v, d) ? Em[v, d] = \\toks. map(\\x. Em x) (trunk Em[toks])\n\n"
            "net = embed(V, DM)",
        )
    if family in ("vlm", "smolvlm"):
        if not tied:
            return src
        v_enc_line = (
            "v_enc = vision(NI, DV, PD, DKV, NHV, DHV, DM, DMP)"
            if family == "vlm"
            else "v_enc = vision(NI, NV, SF2, DV, PD, DKV, NHV, DHV, DM)"
        )
        s = src.replace("mm_fuse(v, dm) ? Em[v, dm] = \\vis toks. Iv vis + It Em[toks]\n\n", "")
        return s.replace(
            "l_out(dm, v) ? RmsW[dm], Wo[v, dm] = map(\\x. Wo rms(x, RmsW, LEPS))\n\n"
            f"{v_enc_line}\n"
            "mm_in = mm_fuse(V, DM)\n"
            "l_dec = ((l_attn(DM, DK, NKV, NG) >> l_ffn(DM, DH)) ** NL) >> l_out(DM, V)\n\n"
            "fit = @ +[i] xent((l_dec(mm_in(v_enc(Patches), Toks)))[i], Toks[i]) / L\n"
            "logits = l_dec(mm_in(v_enc(Patches), Toks))",
            "l_out(dm) ? RmsW[dm] = map(\\x. rms(x, RmsW, LEPS))\n"
            "l_trunk = ((l_attn(DM, DK, NKV, NG) >> l_ffn(DM, DH)) ** NL) >> l_out(DM)\n"
            "mm_fuse(v, dm) ? Em[v, dm] = \\vis toks. map(\\x. Em x) (l_trunk (Iv vis + It Em[toks]))\n\n"
            f"{v_enc_line}\n"
            "mm_in = mm_fuse(V, DM)\n\n"
            "fit = @ +[i] xent((mm_in(v_enc(Patches), Toks))[i], Toks[i]) / L\n"
            "logits = mm_in(v_enc(Patches), Toks)",
        )
    return src


def detect_family(cfg: Mapping[str, Any]) -> str:
    mt = str(cfg.get("model_type", "")).lower()
    archs = " ".join(str(a).lower() for a in cfg.get("architectures", []))
    if any(tag in mt or tag in archs for tag in ("idefics3", "smolvlm")) or ("vision_config" in cfg and "scale_factor" in cfg):
        return "smolvlm"
    if "vision_config" in cfg or any(tag in mt or tag in archs for tag in ("llava", "paligemma", "idefics", "qwen2_vl", "vlm")):
        return "vlm"
    if "gpt2" in mt or "gpt2" in archs:
        return "gpt2"
    if "gemma" in mt or "gemma" in archs:
        return "gemma"
    if any(tag in mt or tag in archs for tag in ("llama", "mistral", "qwen2", "qwen3", "smollm")):
        return "llama"
    raise ValueError(f"Unrecognized HuggingFace model_type='{mt}' architectures={cfg.get('architectures')}")


def _map_gpt2(
    cfg: Mapping[str, Any],
    w: Mapping[str, np.ndarray],
    *,
    seq_len: int,
    dtype,
) -> Tuple[Dict[str, np.ndarray], Dict[str, Any]]:
    dm = int(cfg.get("n_embd", cfg.get("hidden_size")))
    nh = int(cfg.get("n_head", cfg.get("num_attention_heads")))
    nl = int(cfg.get("n_layer", cfg.get("num_hidden_layers")))
    v = int(cfg["vocab_size"])
    dh = int(cfg.get("n_inner") or 4 * dm)
    dk = dm // nh
    eps = float(cfg.get("layer_norm_epsilon", 1e-5))

    wte = _pick(w, ("transformer.wte.weight", "wte.weight")).astype(dtype)
    wpe = _pick(w, ("transformer.wpe.weight", "wpe.weight")).astype(dtype)
    if seq_len > wpe.shape[0]:
        raise ValueError(f"seq_len={seq_len} exceeds GPT-2 max_position_embeddings={wpe.shape[0]}")

    payload: Dict[str, np.ndarray] = {
        "L": np.asarray(float(seq_len), dtype=np.float64),
        "DM": np.asarray(float(dm), dtype=np.float64),
        "NH": np.asarray(float(nh), dtype=np.float64),
        "DK": np.asarray(float(dk), dtype=np.float64),
        "DH": np.asarray(float(dh), dtype=np.float64),
        "NL": np.asarray(float(nl), dtype=np.float64),
        "V": np.asarray(float(v), dtype=np.float64),
        "EPS": np.asarray(eps, dtype=np.float64),
        "Toks": np.zeros((seq_len,), dtype=np.int32),
        "p::embed0.Em": wte,
        "p::embed0.P": np.ascontiguousarray(wpe[:seq_len]),
    }

    for l in range(nl):
        idx = l
        pfx = f"transformer.h.{l}." if f"transformer.h.{l}.ln_1.weight" in w else f"h.{l}."
        c_attn_w = w[f"{pfx}attn.c_attn.weight"].astype(dtype)
        # HF GPT-2 Conv1D stores (in_features, 3*dm); standard Linear stores (3*dm, in_features)
        if c_attn_w.shape == (dm, 3 * dm):
            c_attn_w = c_attn_w.T
        c_attn_b = w[f"{pfx}attn.c_attn.bias"].astype(dtype)
        wq, wk, wv = np.split(c_attn_w, 3, axis=0)
        bq, bk, bv = np.split(c_attn_b, 3, axis=0)

        c_proj_w = w[f"{pfx}attn.c_proj.weight"].astype(dtype)
        if c_proj_w.shape == (dm, dm):
            # GPT-2 Conv1D is x @ W + b -> linear weight is W.T: (out=dm, in=dm)
            c_proj_w = c_proj_w.T
        c_proj_b = w[f"{pfx}attn.c_proj.bias"].astype(dtype)
        # Wo in SEL has shape [nh, dm, dk] summing Wo[h] @ ctx[h] over h
        wo = np.ascontiguousarray(c_proj_w.reshape(dm, nh, dk).transpose(1, 0, 2))

        fc_w = w[f"{pfx}mlp.c_fc.weight"].astype(dtype)
        if fc_w.shape == (dm, dh):
            fc_w = fc_w.T
        fc_b = w[f"{pfx}mlp.c_fc.bias"].astype(dtype)
        proj_w = w[f"{pfx}mlp.c_proj.weight"].astype(dtype)
        if proj_w.shape == (dh, dm):
            proj_w = proj_w.T
        proj_b = w[f"{pfx}mlp.c_proj.bias"].astype(dtype)

        payload[f"p::attn{idx}.LnW"] = w[f"{pfx}ln_1.weight"].astype(dtype)
        payload[f"p::attn{idx}.LnB"] = w[f"{pfx}ln_1.bias"].astype(dtype)
        payload[f"p::attn{idx}.Wq"] = np.ascontiguousarray(wq.reshape(nh, dk, dm))
        payload[f"p::attn{idx}.bq"] = np.ascontiguousarray(bq.reshape(nh, dk))
        payload[f"p::attn{idx}.Wk"] = np.ascontiguousarray(wk.reshape(nh, dk, dm))
        payload[f"p::attn{idx}.bk"] = np.ascontiguousarray(bk.reshape(nh, dk))
        payload[f"p::attn{idx}.Wv"] = np.ascontiguousarray(wv.reshape(nh, dk, dm))
        payload[f"p::attn{idx}.bv"] = np.ascontiguousarray(bv.reshape(nh, dk))
        payload[f"p::attn{idx}.Wo"] = wo
        payload[f"p::attn{idx}.bo"] = c_proj_b

        payload[f"p::ffn{idx}.LnW"] = w[f"{pfx}ln_2.weight"].astype(dtype)
        payload[f"p::ffn{idx}.LnB"] = w[f"{pfx}ln_2.bias"].astype(dtype)
        payload[f"p::ffn{idx}.W1"] = np.ascontiguousarray(fc_w)
        payload[f"p::ffn{idx}.b1"] = fc_b
        payload[f"p::ffn{idx}.W2"] = np.ascontiguousarray(proj_w)
        payload[f"p::ffn{idx}.b2"] = proj_b

    ln_f_w = _pick(w, ("transformer.ln_f.weight", "ln_f.weight")).astype(dtype)
    ln_f_b = _pick(w, ("transformer.ln_f.bias", "ln_f.bias")).astype(dtype)
    lm_head_raw = _pick(w, ("lm_head.weight",), required=False)
    lm_head = lm_head_raw.astype(dtype) if lm_head_raw is not None else None
    tied = _is_tied_embeddings(cfg, lm_head, wte)
    payload["p::out0.LnW"] = ln_f_w
    payload["p::out0.LnB"] = ln_f_b
    if not tied:
        payload["p::out0.Wo"] = lm_head if lm_head is not None else wte
    return payload, {"L": seq_len, "DM": dm, "NH": nh, "DK": dk, "DH": dh, "NL": nl, "V": v, "tied_embeddings": tied}


def _map_llama_or_gemma(
    family: str,
    cfg: Mapping[str, Any],
    w: Mapping[str, np.ndarray],
    *,
    seq_len: int,
    dtype,
    prefix: str = "model.",
    mod_prefix: str = "",
    top_tie: Optional[bool] = None,
) -> Tuple[Dict[str, np.ndarray], Dict[str, Any]]:
    dm = int(cfg["hidden_size"])
    nh = int(cfg["num_attention_heads"])
    nkv = int(cfg.get("num_key_value_heads", nh))
    if nh % nkv != 0:
        raise ValueError(f"num_attention_heads={nh} must be divisible by num_key_value_heads={nkv}")
    ng = nh // nkv
    dk = int(cfg.get("head_dim", dm // nh))
    dh = int(cfg["intermediate_size"])
    nl = int(cfg["num_hidden_layers"])
    v = int(cfg["vocab_size"])
    eps = float(cfg.get("rms_norm_eps", 1e-6))
    theta = float(cfg.get("rope_theta", 10000.0))

    cos, sin, rot = build_rope_tables(seq_len, dk, theta=theta, dtype=dtype)
    em = _pick(
        w,
        (
            f"{prefix}embed_tokens.weight",
            "model.text_model.embed_tokens.weight",
            "language_model.model.embed_tokens.weight",
            "embed_tokens.weight",
        ),
    ).astype(dtype)

    payload: Dict[str, np.ndarray] = {
        "L": np.asarray(float(seq_len), dtype=np.float64),
        "DM": np.asarray(float(dm), dtype=np.float64),
        "NKV": np.asarray(float(nkv), dtype=np.float64),
        "NG": np.asarray(float(ng), dtype=np.float64),
        "DK": np.asarray(float(dk), dtype=np.float64),
        "DH": np.asarray(float(dh), dtype=np.float64),
        "NL": np.asarray(float(nl), dtype=np.float64),
        "V": np.asarray(float(v), dtype=np.float64),
        "Cos": cos,
        "Sin": sin,
        "Rot": rot,
    }
    if not mod_prefix:
        payload["EPS"] = np.asarray(eps, dtype=np.float64)
        payload["Toks"] = np.zeros((seq_len,), dtype=np.int32)
        payload["p::embed0.Em"] = em
    else:
        payload["LEPS"] = np.asarray(eps, dtype=np.float64)
        payload["p::mm_fuse0.Em"] = em

    attn_mod = f"{mod_prefix}attn"
    ffn_mod = f"{mod_prefix}ffn"
    out_mod = f"{mod_prefix}out"

    for l in range(nl):
        idx = l
        if f"{prefix}layers.{l}.self_attn.q_proj.weight" in w:
            lp = f"{prefix}layers.{l}."
        elif f"model.text_model.layers.{l}.self_attn.q_proj.weight" in w:
            lp = f"model.text_model.layers.{l}."
        else:
            lp = f"language_model.model.layers.{l}."
        wq = w[f"{lp}self_attn.q_proj.weight"].astype(dtype).reshape(nkv, ng, dk, dm)
        wk = w[f"{lp}self_attn.k_proj.weight"].astype(dtype).reshape(nkv, dk, dm)
        wv = w[f"{lp}self_attn.v_proj.weight"].astype(dtype).reshape(nkv, dk, dm)
        # HF o_proj has shape (dm, nh*dk) = (dm, nkv*ng*dk) -> SEL Wo[nkv, ng, dm, dk]
        wo = np.ascontiguousarray(
            w[f"{lp}self_attn.o_proj.weight"].astype(dtype).reshape(dm, nkv, ng, dk).transpose(1, 2, 0, 3)
        )

        payload[f"p::{attn_mod}{idx}.RmsW"] = w[f"{lp}input_layernorm.weight"].astype(dtype)
        payload[f"p::{attn_mod}{idx}.Wq"] = np.ascontiguousarray(wq)
        payload[f"p::{attn_mod}{idx}.Wk"] = np.ascontiguousarray(wk)
        payload[f"p::{attn_mod}{idx}.Wv"] = np.ascontiguousarray(wv)
        payload[f"p::{attn_mod}{idx}.Wo"] = wo

        if family != "gemma":
            bq = w.get(f"{lp}self_attn.q_proj.bias")
            bk = w.get(f"{lp}self_attn.k_proj.bias")
            bv = w.get(f"{lp}self_attn.v_proj.bias")
            payload[f"p::{attn_mod}{idx}.bq"] = (
                np.ascontiguousarray(bq.astype(dtype).reshape(nkv, ng, dk))
                if bq is not None
                else np.zeros((nkv, ng, dk), dtype=dtype)
            )
            payload[f"p::{attn_mod}{idx}.bk"] = (
                np.ascontiguousarray(bk.astype(dtype).reshape(nkv, dk))
                if bk is not None
                else np.zeros((nkv, dk), dtype=dtype)
            )
            payload[f"p::{attn_mod}{idx}.bv"] = (
                np.ascontiguousarray(bv.astype(dtype).reshape(nkv, dk))
                if bv is not None
                else np.zeros((nkv, dk), dtype=dtype)
            )

        payload[f"p::{ffn_mod}{idx}.RmsW"] = w[f"{lp}post_attention_layernorm.weight"].astype(dtype)
        payload[f"p::{ffn_mod}{idx}.Wg"] = np.ascontiguousarray(w[f"{lp}mlp.gate_proj.weight"].astype(dtype))
        payload[f"p::{ffn_mod}{idx}.Wu"] = np.ascontiguousarray(w[f"{lp}mlp.up_proj.weight"].astype(dtype))
        payload[f"p::{ffn_mod}{idx}.Wd"] = np.ascontiguousarray(w[f"{lp}mlp.down_proj.weight"].astype(dtype))

    norm_w = _pick(
        w,
        (
            f"{prefix}norm.weight",
            "model.text_model.norm.weight",
            "language_model.model.norm.weight",
            "norm.weight",
        ),
    ).astype(dtype)
    lm_head_raw = _pick(
        w,
        ("lm_head.weight", "model.text_model.lm_head.weight", "language_model.lm_head.weight"),
        required=False,
    )
    lm_head = lm_head_raw.astype(dtype) if lm_head_raw is not None else None
    tied = _is_tied_embeddings(cfg, lm_head, em, top_tie=top_tie)
    payload[f"p::{out_mod}0.RmsW"] = norm_w
    if not tied:
        payload[f"p::{out_mod}0.Wo"] = lm_head if lm_head is not None else em
    return payload, {
        "L": seq_len,
        "DM": dm,
        "NH": nh,
        "NKV": nkv,
        "NG": ng,
        "DK": dk,
        "DH": dh,
        "NL": nl,
        "V": v,
        "tied_embeddings": tied,
    }


def _map_vlm(
    cfg: Mapping[str, Any],
    w: Mapping[str, np.ndarray],
    *,
    text_seq_len: int,
    dtype,
) -> Tuple[Dict[str, np.ndarray], Dict[str, Any]]:
    vcfg = cfg["vision_config"]
    tcfg = cfg.get("text_config", cfg)

    dv = int(vcfg["hidden_size"])
    nhv = int(vcfg["num_attention_heads"])
    dkv = dv // nhv
    dhv = int(vcfg["intermediate_size"])
    nvl = int(vcfg["num_hidden_layers"])
    img_size = int(vcfg.get("image_size", 224))
    patch_size = int(vcfg.get("patch_size", 14))
    channels = int(vcfg.get("num_channels", 3))
    ni = (img_size // patch_size) ** 2
    pd = channels * patch_size * patch_size
    veps = float(vcfg.get("layer_norm_eps", 1e-6))

    dm = int(tcfg["hidden_size"])
    dmp = int(cfg.get("projector_hidden_size", dm))
    total_l = ni + int(text_seq_len)

    lang_payload, lang_dims = _map_llama_or_gemma(
        "llama",
        tcfg,
        w,
        seq_len=total_l,
        dtype=dtype,
        prefix="language_model.model." if "language_model.model.embed_tokens.weight" in w else "model.",
        mod_prefix="l_",
        top_tie=cfg.get("tie_word_embeddings"),
    )

    vp = "vision_tower.vision_model." if "vision_tower.vision_model.embeddings.patch_embedding.weight" in w else "vision_model."
    wp_conv = w[f"{vp}embeddings.patch_embedding.weight"].astype(dtype)  # (DV, C, P, P) or (DV, PD)
    wp = np.ascontiguousarray(wp_conv.reshape(dv, pd))
    bp_raw = w.get(f"{vp}embeddings.patch_embedding.bias")
    bp = bp_raw.astype(dtype) if bp_raw is not None else np.zeros((dv,), dtype=dtype)
    pv = np.ascontiguousarray(w[f"{vp}embeddings.position_embedding.weight"].astype(dtype)[:ni])

    iv = np.zeros((total_l, ni), dtype=dtype)
    for t in range(ni):
        iv[t, t] = 1.0
    it = np.zeros((total_l, total_l), dtype=dtype)
    for t in range(ni, total_l):
        it[t, t] = 1.0

    payload = dict(lang_payload)
    payload.update(
        {
            "NI": np.asarray(float(ni), dtype=np.float64),
            "PD": np.asarray(float(pd), dtype=np.float64),
            "DV": np.asarray(float(dv), dtype=np.float64),
            "NHV": np.asarray(float(nhv), dtype=np.float64),
            "DKV": np.asarray(float(dkv), dtype=np.float64),
            "DHV": np.asarray(float(dhv), dtype=np.float64),
            "NVL": np.asarray(float(nvl), dtype=np.float64),
            "DMP": np.asarray(float(dmp), dtype=np.float64),
            "VEPS": np.asarray(veps, dtype=np.float64),
            "Iv": iv,
            "It": it,
            "Patches": np.zeros((ni, pd), dtype=dtype),
            "Toks": np.zeros((total_l,), dtype=np.int32),
            "p::v_embed0.Wp": wp,
            "p::v_embed0.bp": bp,
            "p::v_embed0.Pv": pv,
        }
    )

    for l in range(nvl):
        idx = l
        lp = f"{vp}encoder.layers.{l}."
        wq = w[f"{lp}self_attn.q_proj.weight"].astype(dtype).reshape(nhv, dkv, dv)
        bq = w[f"{lp}self_attn.q_proj.bias"].astype(dtype).reshape(nhv, dkv)
        wk = w[f"{lp}self_attn.k_proj.weight"].astype(dtype).reshape(nhv, dkv, dv)
        bk = w[f"{lp}self_attn.k_proj.bias"].astype(dtype).reshape(nhv, dkv)
        wv = w[f"{lp}self_attn.v_proj.weight"].astype(dtype).reshape(nhv, dkv, dv)
        bv = w[f"{lp}self_attn.v_proj.bias"].astype(dtype).reshape(nhv, dkv)
        wo = np.ascontiguousarray(
            w[f"{lp}self_attn.out_proj.weight"].astype(dtype).reshape(dv, nhv, dkv).transpose(1, 0, 2)
        )
        bo = w[f"{lp}self_attn.out_proj.bias"].astype(dtype)

        payload[f"p::v_attn{idx}.LnW"] = w[f"{lp}layer_norm1.weight"].astype(dtype)
        payload[f"p::v_attn{idx}.LnB"] = w[f"{lp}layer_norm1.bias"].astype(dtype)
        payload[f"p::v_attn{idx}.Wq"] = np.ascontiguousarray(wq)
        payload[f"p::v_attn{idx}.bq"] = np.ascontiguousarray(bq)
        payload[f"p::v_attn{idx}.Wk"] = np.ascontiguousarray(wk)
        payload[f"p::v_attn{idx}.bk"] = np.ascontiguousarray(bk)
        payload[f"p::v_attn{idx}.Wv"] = np.ascontiguousarray(wv)
        payload[f"p::v_attn{idx}.bv"] = np.ascontiguousarray(bv)
        payload[f"p::v_attn{idx}.Wo"] = wo
        payload[f"p::v_attn{idx}.bo"] = bo

        payload[f"p::v_mlp{idx}.LnW"] = w[f"{lp}layer_norm2.weight"].astype(dtype)
        payload[f"p::v_mlp{idx}.LnB"] = w[f"{lp}layer_norm2.bias"].astype(dtype)
        payload[f"p::v_mlp{idx}.W1"] = np.ascontiguousarray(w[f"{lp}mlp.fc1.weight"].astype(dtype))
        payload[f"p::v_mlp{idx}.b1"] = w[f"{lp}mlp.fc1.bias"].astype(dtype)
        payload[f"p::v_mlp{idx}.W2"] = np.ascontiguousarray(w[f"{lp}mlp.fc2.weight"].astype(dtype))
        payload[f"p::v_mlp{idx}.b2"] = w[f"{lp}mlp.fc2.bias"].astype(dtype)

    post_ln_w = _pick(w, (f"{vp}post_layernorm.weight",), required=False)
    post_ln_b = _pick(w, (f"{vp}post_layernorm.bias",), required=False)
    mm_p = "multi_modal_projector." if "multi_modal_projector.linear_1.weight" in w else "projector."
    payload["p::v_proj0.LnW"] = post_ln_w.astype(dtype) if post_ln_w is not None else np.ones((dv,), dtype=dtype)
    payload["p::v_proj0.LnB"] = post_ln_b.astype(dtype) if post_ln_b is not None else np.zeros((dv,), dtype=dtype)
    payload["p::v_proj0.W1"] = np.ascontiguousarray(w[f"{mm_p}linear_1.weight"].astype(dtype))
    payload["p::v_proj0.b1"] = w[f"{mm_p}linear_1.bias"].astype(dtype)
    payload["p::v_proj0.W2"] = np.ascontiguousarray(w[f"{mm_p}linear_2.weight"].astype(dtype))
    payload["p::v_proj0.b2"] = w[f"{mm_p}linear_2.bias"].astype(dtype)

    dims = dict(lang_dims)
    dims.update({"NI": ni, "NT": int(text_seq_len), "PD": pd, "DV": dv, "NHV": nhv, "NVL": nvl, "DMP": dmp})
    return payload, dims


def _map_smolvlm(
    cfg: Mapping[str, Any],
    w: Mapping[str, np.ndarray],
    *,
    text_seq_len: int,
    dtype,
) -> Tuple[Dict[str, np.ndarray], Dict[str, Any]]:
    """Map SmolVLM / Idefics3 (`SigLIP Tanh-GELU` + `pixel_shuffle(scale_factor)` + no-bias Linear connector + `RoPE-GQA-SwiGLU`)."""
    vcfg = cfg["vision_config"]
    tcfg = cfg.get("text_config", cfg)

    dv = int(vcfg["hidden_size"])
    nhv = int(vcfg["num_attention_heads"])
    dkv = dv // nhv
    dhv = int(vcfg["intermediate_size"])
    nvl = int(vcfg["num_hidden_layers"])
    img_size = int(vcfg.get("image_size", 512))
    patch_size = int(vcfg.get("patch_size", 16))
    channels = int(vcfg.get("num_channels", 3))
    sf = int(cfg.get("scale_factor", tcfg.get("pixel_shuffle_factor", 4)))
    gh = img_size // patch_size
    gw = img_size // patch_size
    if gh % sf != 0 or gw % sf != 0:
        raise ValueError(f"Patch grid ({gh}x{gw}) must be divisible by scale_factor={sf}")
    ni = gh * gw
    sf2 = sf * sf
    oh, ow = gh // sf, gw // sf
    nv = oh * ow
    pd = channels * patch_size * patch_size
    veps = float(vcfg.get("layer_norm_eps", 1e-6))

    dm = int(tcfg["hidden_size"])
    total_l = nv + int(text_seq_len)

    t_prefix = (
        "model.text_model."
        if "model.text_model.embed_tokens.weight" in w
        else ("language_model.model." if "language_model.model.embed_tokens.weight" in w else "model.")
    )
    lang_payload, lang_dims = _map_llama_or_gemma(
        "llama",
        tcfg,
        w,
        seq_len=total_l,
        dtype=dtype,
        prefix=t_prefix,
        mod_prefix="l_",
        top_tie=cfg.get("tie_word_embeddings"),
    )

    vp = (
        "model.vision_model."
        if "model.vision_model.embeddings.patch_embedding.weight" in w
        else ("vision_tower.vision_model." if "vision_tower.vision_model.embeddings.patch_embedding.weight" in w else "vision_model.")
    )
    wp_conv = w[f"{vp}embeddings.patch_embedding.weight"].astype(dtype)
    wp = np.ascontiguousarray(wp_conv.reshape(dv, pd))
    bp_raw = w.get(f"{vp}embeddings.patch_embedding.bias")
    bp = bp_raw.astype(dtype) if bp_raw is not None else np.zeros((dv,), dtype=dtype)
    pv = np.ascontiguousarray(w[f"{vp}embeddings.position_embedding.weight"].astype(dtype)[:ni])

    # Build exact Idefics3 pixel_shuffle gather matrix Ps[sf2, nv, ni]
    ps = np.zeros((sf2, nv, ni), dtype=dtype)
    for br in range(oh):
        for bc in range(ow):
            t = br * ow + bc
            for sr in range(sf):
                for sc in range(sf):
                    s = sr * sf + sc
                    ps[s, t, (br * sf + sr) * gw + (bc * sf + sc)] = 1.0

    iv = np.zeros((total_l, nv), dtype=dtype)
    for t in range(nv):
        iv[t, t] = 1.0
    it = np.zeros((total_l, total_l), dtype=dtype)
    for t in range(nv, total_l):
        it[t, t] = 1.0

    payload = dict(lang_payload)
    payload.update(
        {
            "NI": np.asarray(float(ni), dtype=np.float64),
            "NV": np.asarray(float(nv), dtype=np.float64),
            "SF2": np.asarray(float(sf2), dtype=np.float64),
            "PD": np.asarray(float(pd), dtype=np.float64),
            "DV": np.asarray(float(dv), dtype=np.float64),
            "NHV": np.asarray(float(nhv), dtype=np.float64),
            "DKV": np.asarray(float(dkv), dtype=np.float64),
            "DHV": np.asarray(float(dhv), dtype=np.float64),
            "NVL": np.asarray(float(nvl), dtype=np.float64),
            "VEPS": np.asarray(veps, dtype=np.float64),
            "Ps": ps,
            "Iv": iv,
            "It": it,
            "Patches": np.zeros((ni, pd), dtype=dtype),
            "Toks": np.zeros((total_l,), dtype=np.int32),
            "p::v_embed0.Wp": wp,
            "p::v_embed0.bp": bp,
            "p::v_embed0.Pv": pv,
        }
    )

    for l in range(nvl):
        lp = f"{vp}encoder.layers.{l}."
        wq = w[f"{lp}self_attn.q_proj.weight"].astype(dtype).reshape(nhv, dkv, dv)
        bq = w[f"{lp}self_attn.q_proj.bias"].astype(dtype).reshape(nhv, dkv)
        wk = w[f"{lp}self_attn.k_proj.weight"].astype(dtype).reshape(nhv, dkv, dv)
        bk = w[f"{lp}self_attn.k_proj.bias"].astype(dtype).reshape(nhv, dkv)
        wv = w[f"{lp}self_attn.v_proj.weight"].astype(dtype).reshape(nhv, dkv, dv)
        bv = w[f"{lp}self_attn.v_proj.bias"].astype(dtype).reshape(nhv, dkv)
        wo = np.ascontiguousarray(
            w[f"{lp}self_attn.out_proj.weight"].astype(dtype).reshape(dv, nhv, dkv).transpose(1, 0, 2)
        )
        bo = w[f"{lp}self_attn.out_proj.bias"].astype(dtype)

        payload[f"p::v_attn{l}.LnW"] = w[f"{lp}layer_norm1.weight"].astype(dtype)
        payload[f"p::v_attn{l}.LnB"] = w[f"{lp}layer_norm1.bias"].astype(dtype)
        payload[f"p::v_attn{l}.Wq"] = np.ascontiguousarray(wq)
        payload[f"p::v_attn{l}.bq"] = np.ascontiguousarray(bq)
        payload[f"p::v_attn{l}.Wk"] = np.ascontiguousarray(wk)
        payload[f"p::v_attn{l}.bk"] = np.ascontiguousarray(bk)
        payload[f"p::v_attn{l}.Wv"] = np.ascontiguousarray(wv)
        payload[f"p::v_attn{l}.bv"] = np.ascontiguousarray(bv)
        payload[f"p::v_attn{l}.Wo"] = wo
        payload[f"p::v_attn{l}.bo"] = bo

        payload[f"p::v_mlp{l}.LnW"] = w[f"{lp}layer_norm2.weight"].astype(dtype)
        payload[f"p::v_mlp{l}.LnB"] = w[f"{lp}layer_norm2.bias"].astype(dtype)
        payload[f"p::v_mlp{l}.W1"] = np.ascontiguousarray(w[f"{lp}mlp.fc1.weight"].astype(dtype))
        payload[f"p::v_mlp{l}.b1"] = w[f"{lp}mlp.fc1.bias"].astype(dtype)
        payload[f"p::v_mlp{l}.W2"] = np.ascontiguousarray(w[f"{lp}mlp.fc2.weight"].astype(dtype))
        payload[f"p::v_mlp{l}.b2"] = w[f"{lp}mlp.fc2.bias"].astype(dtype)

    post_ln_w = _pick(w, (f"{vp}post_layernorm.weight",), required=False)
    post_ln_b = _pick(w, (f"{vp}post_layernorm.bias",), required=False)
    w_proj = _pick(
        w,
        (
            "model.connector.modality_projection.proj.weight",
            "connector.modality_projection.proj.weight",
        ),
    ).astype(dtype)  # (dm, sf2 * dv)
    wc = np.ascontiguousarray(w_proj.reshape(dm, sf2, dv).transpose(1, 0, 2))  # (sf2, dm, dv)

    payload["p::v_conn0.LnW"] = post_ln_w.astype(dtype) if post_ln_w is not None else np.ones((dv,), dtype=dtype)
    payload["p::v_conn0.LnB"] = post_ln_b.astype(dtype) if post_ln_b is not None else np.zeros((dv,), dtype=dtype)
    payload["p::v_conn0.Wc"] = wc

    dims = dict(lang_dims)
    dims.update({"NI": ni, "NV": nv, "SF": sf, "NT": int(text_seq_len), "PD": pd, "DV": dv, "NHV": nhv, "NVL": nvl})
    return payload, dims


def ingest_model(
    source: Path | str,
    out_dir: Path | str,
    *,
    seq_len: int = 32,
    family: Optional[str] = None,
    dtype=np.float32,
    emit_safetensors: bool = False,
    emit_npz: bool = True,
) -> IngestResult:
    """Ingest a local HuggingFace directory (or HF Hub repo ID) into `<out_dir>/model.sel` + `tensors.npz` / `tensors.safetensors`."""
    src_str = str(source)
    src_path = Path(src_str).expanduser()
    if not src_path.exists() and "/" in src_str:
        from huggingface_hub import snapshot_download

        src_path = Path(
            snapshot_download(
                repo_id=src_str,
                allow_patterns=["config.json", "*.safetensors", "*.safetensors.index.json", "tokenizer.json"],
            )
        )

    cfg_path = src_path / "config.json"
    if not cfg_path.is_file():
        raise FileNotFoundError(f"Missing config.json in {src_path}")
    cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
    fam = family or detect_family(cfg)
    weights = load_safetensors(src_path)

    if fam == "gpt2":
        payload, dims = _map_gpt2(cfg, weights, seq_len=seq_len, dtype=dtype)
    elif fam in ("llama", "gemma"):
        payload, dims = _map_llama_or_gemma(fam, cfg, weights, seq_len=seq_len, dtype=dtype)
    elif fam == "vlm":
        payload, dims = _map_vlm(cfg, weights, text_seq_len=seq_len, dtype=dtype)
    elif fam == "smolvlm":
        payload, dims = _map_smolvlm(cfg, weights, text_seq_len=seq_len, dtype=dtype)
    else:
        raise ValueError(f"Unknown model family '{fam}'")

    out_p = Path(out_dir).expanduser()
    out_p.mkdir(parents=True, exist_ok=True)
    sel_dst = out_p / "model.sel"
    npz_dst = out_p / "tensors.npz"
    st_dst = (out_p / "tensors.safetensors") if emit_safetensors else None
    tied = bool(dims.get("tied_embeddings", False))
    sel_dst.write_text(_render_sel_template(fam, tied=tied), encoding="utf-8")
    if emit_npz:
        np.savez(npz_dst, **payload)
    if st_dst is not None:
        save_safetensors_file(st_dst, payload)

    param_count = int(sum(arr.size for k, arr in payload.items() if k.startswith("p::")))
    return IngestResult(
        family=fam,
        sel_path=sel_dst,
        npz_path=npz_dst if emit_npz else (st_dst or npz_dst),
        param_count=param_count,
        dims=dims,
        safetensors_path=st_dst,
    )


def _shift_layer_indices(payload: Dict[str, np.ndarray], prefixes: Tuple[str, ...], nl: int) -> Dict[str, np.ndarray]:
    out: Dict[str, np.ndarray] = {}
    for k, v in payload.items():
        replaced = False
        for pfx in prefixes:
            for l in range(nl):
                tag = f"p::{pfx}{l + 1}."
                if k.startswith(tag):
                    out[f"p::{pfx}{l + 2}.{k[len(tag):]}"] = v
                    replaced = True
                    break
            if replaced:
                break
        if not replaced:
            out[k] = v
    return out


def _unshift_layer_1(payload: Dict[str, np.ndarray], prefixes: Tuple[str, ...]) -> Dict[str, np.ndarray]:
    out: Dict[str, np.ndarray] = {}
    for k, v in payload.items():
        replaced = False
        for pfx in prefixes:
            tag = f"p::{pfx}2."
            if k.startswith(tag):
                out[f"p::{pfx}1.{k[len(tag):]}"] = v
                replaced = True
                break
        if not replaced:
            out[k] = v
    return out
