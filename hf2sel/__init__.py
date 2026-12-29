"""hf2sel — Ingest HuggingFace / safetensors LLMs & Visual LLMs into pure Selection Calculus (.sel) + tensors.npz."""

from hf2sel.ingest import (
    IngestResult,
    build_rope_tables,
    ingest_model,
    load_safetensors,
    patchify_image,
)

__all__ = [
    "IngestResult",
    "build_rope_tables",
    "ingest_model",
    "load_safetensors",
    "patchify_image",
]
