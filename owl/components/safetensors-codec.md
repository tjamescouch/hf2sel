# safetensors-codec

reads single or sharded `.safetensors` checkpoints and writes flat `.npz` or 8-byte-aligned `mmap`-ready `.safetensors` archives in pure Python and NumPy.

## state

- decoded tensor map from string key to contiguous NumPy array or 0D scalar
- parsed `.safetensors` JSON header (`dtype`, `shape`, `data_offsets`) and optional multi-shard `weight_map` from `model.safetensors.index.json`

## capabilities

- load tensors from a single `.safetensors` file, an indexed multi-shard directory (`model.safetensors.index.json`), or all `*.safetensors` shards in a directory while ignoring `__metadata__`
- decode little-endian `F64`, `F32`, `F16`, `BF16`, `I64`, and `I32` buffers into NumPy arrays
- write 8-byte-aligned `.safetensors` archives encoding 0D `float64` scalars as `F64`, signed integers as `I64`/`I32`, unsigned bytes/booleans as `U8`, and floating-point weights as `F32` or round-to-nearest-even `BF16`
- write uncompressed `.npz` weight archives (`tensors.npz`)
- ingest 4-bit and 8-bit group-quantized safetensors checkpoints (`U4`/`I4` GPTQ/AWQ/MLX packed nibbles, `I8`, `F8_E4M3`, `F8_E5M2` with per-group `scales` and `zeros`/`biases`) and lower dequantized contractions cleanly across Metal, CUDA, and WebGPU WGSL [not-implemented: 4-bit / 8-bit group-quantized safetensors lowering across Metal, CUDA, and WebGPU WGSL]
- stream multi-gigabyte multi-shard checkpoints directly to the output archive without holding the merged weight dictionary in RAM [partial: materializes the full tensor map in host memory]

## interfaces

exposes:
- `load_safetensors(model_dir_or_file)` -> `{name: ndarray}`
- `load_safetensors_file(path)` -> `{name: ndarray}`
- `save_safetensors_file(path, tensors, *, bf16=False)`

depends on:
- local `.safetensors` and `model.safetensors.index.json` files

## invariants

- written `.safetensors` JSON headers are right-padded with ASCII spaces (`0x20`) to an exact multiple of 8 bytes
- 0D `F64` scalars retain `float64` precision; non-scalar `F64`, `F16`, and `BF16` tensors decode to `float32`; `I64` tensors decode to `int32`
- files under 8 bytes or declaring a header length beyond EOF raise `ValueError`; directories without `*.safetensors` files raise `FileNotFoundError`
- tensor `data_offsets` outside the data section, or whose byte length does not match `dtype` × `shape`, raise `ValueError`
