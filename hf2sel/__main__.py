"""CLI entry point: `python -m hf2sel <source_dir_or_hf_repo> -o <out_dir> [--seq-len 128]`."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from hf2sel.ingest import ingest_model


def main() -> None:
    ap = argparse.ArgumentParser(
        prog="hf2sel",
        description="Ingest a HuggingFace / safetensors LLM or Visual LLM into pure .sel + tensors.npz.",
    )
    ap.add_argument("source", help="Local directory with config.json + *.safetensors, or HuggingFace repo ID (org/model)")
    ap.add_argument("-o", "--out", required=True, help="Output directory for model.sel and tensors.npz")
    ap.add_argument("--seq-len", type=int, default=64, help="Token sequence length L (or text token length NT for VLM)")
    ap.add_argument("--family", choices=["gpt2", "llama", "gemma", "vlm", "smolvlm"], default=None, help="Override detected family")
    ap.add_argument("--format", choices=["npz", "safetensors", "both"], default="npz", help="Weight archive format (sel2metal supports mmap .safetensors & .npz)")
    args = ap.parse_args()

    res = ingest_model(
        args.source,
        Path(args.out),
        seq_len=args.seq_len,
        family=args.family,
        emit_npz=(args.format in ("npz", "both")),
        emit_safetensors=(args.format in ("safetensors", "both")),
    )
    print(
        json.dumps(
            {
                "family": res.family,
                "sel": str(res.sel_path),
                "npz": str(res.npz_path) if args.format in ("npz", "both") else None,
                "safetensors": str(res.safetensors_path) if res.safetensors_path else None,
                "parameters": res.param_count,
                "dims": res.dims,
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
