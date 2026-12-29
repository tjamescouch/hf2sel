# safetensors-codec

reads single or sharded `.safetensors` checkpoints and writes flat `.npz` or `mmap`-ready `.safetensors` tensor archives.

## state

- tensor map: string tensor name to contiguous in-memory array (or 0-dimensional scalar)
- safetensors header table: per-tensor `dtype`, `shape`, and `[start, end]` byte offsets
- shard index: `weight_map` from `model.safetensors.index.json` when checkpoints span multiple shard files

## capabilities

- load tensors from a single `.safetensors` file, an indexed multi-shard directory (`model.safetensors.index.json`), or all `*.safetensors` files in a directory
- ignore optional `__metadata__` entries in `.safetensors` JSON headers
- decode little-endian `F64`, `F32`, `F16`, `BF16`, `I64`, and `I32` tensor buffers into standard arrays
- write 8-byte-aligned `.safetensors` files encoding 0D `float64` scalars as `F64`, signed integers as `I64` or `I32`, unsigned integers and booleans as `U8`, and floating-point weights as `F32` or round-to-nearest-even `BF16`
- write uncompressed `.npz` tensor archives (`tensors.npz`)
- decode quantized or sub-byte safetensors dtypes (`F8_E4M3`, `F8_E5M2`, `I8`, `U4`, GPTQ, AWQ) [not-implemented: raises ValueError on dtypes outside F64, F32, F16, BF16, I64, and I32]
- stream multi-gigabyte shards from disk to output archive without materializing the full merged dictionary in host memory [partial: reads and writes the complete tensor map in RAM]

## interfaces

exposes:
- `load_safetensors(model_dir_or_file)` - returns merged `{name: ndarray}` dictionary from a file or directory
- `load_safetensors_file(path)` - decodes a single `.safetensors` file
- `save_safetensors_file(path, tensors, *, bf16=False)` - writes a `.safetensors` archive directly consumable by `sel2metal --data`

depends on:
- local filesystem `.safetensors` and `model.safetensors.index.json` files

## invariants

- written `.safetensors` JSON headers are right-padded with ASCII spaces (`0x20`) to a multiple of 8 bytes
- 0-dimensional `F64` scalars preserve 64-bit precision; non-scalar `F64`, `F16`, and `BF16` tensors decode to `float32`; `I64` tensors decode to `int32`
- files shorter than 8 bytes or declaring a header length past end-of-file raise `ValueError`
- a directory containing no `*.safetensors` files raises `FileNotFoundError`
