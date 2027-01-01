<div align="center">

# `blood_cuda`

**Zero-CUDA-header NVIDIA GPU library for [Blood](https://blood-lang.org/).**  
CUDA Driver · PTX JIT · NVRTC · cuBLAS SGEMM · Transformer kernels — with compile-time linear VRAM safety.

[![Blood](https://img.shields.io/badge/Blood-0.0.28%2B-dc2626?style=flat-square)](https://blood-lang.org/)
[![License](https://img.shields.io/badge/License-MIT-111111?style=flat-square)](LICENSE)
[![Platform](https://img.shields.io/badge/Platform-Linux-333333?style=flat-square)](#requirements)
[![CUDA](https://img.shields.io/badge/CUDA-No_Headers_%7C_No_nvcc-76b900?style=flat-square)](#library-discovery)

</div>

---

## How It Uses Blood
- **Compile-time linear VRAM safety:** GPU contexts, buffers, modules, and cuBLAS handles are `linear` values released with `defer` (`ctx.close()`, `buf.free()`).
- **Scoped FFI effects:** All CUDA calls live behind the `cuda.CudaFfi` capability (`allow_ffi: true`) so callers explicitly opt in.
- **Zero-header runtime loading:** `cuda/csrc/blood_cuda_shim.c` links only `libcuda` and `libdl`, lazily `dlopen`ing `libnvrtc` and `libcublas` at runtime — no CUDA Toolkit headers or `nvcc` required.

## Requirements
- **Linux** (`cuda/package.blood` currently configures `linux: Link` only)
- [Blood](https://blood-lang.org/) (`0.0.28+`)
- NVIDIA driver (`libcuda.so.1`) — optional `libnvrtc` / `libcublas` for CUDA C++ JIT compilation and `sgemm`

## Install

```bash
blood pkg add github:Sourodip-1/blood-cuda@v0.1.0 --path cuda
```

> Make sure the dependency entry sets `allow_ffi: true` in your `package.blood` (because `cuda` links `csrc/blood_cuda_shim.c`, `libcuda`, and `libdl`).

```blood
// package.blood
Package {
    name: "my_app"
    entry: "my_app.main"
    deps: [
        Dep {
            name: "cuda"
            source: .Git {
                url: "https://github.com/Sourodip-1/blood-cuda.git"
                tag: "v0.1.0"
                path: "cuda"
            }
            allow_ffi: true
        }
    ]
}
```

## Working Example

```blood
// main.blood
pub fn main() fails { cuda.CudaError, std.sys.IoError } {
    provide { std.sys.Host } {
        provide { cuda.CudaFfi } {
            let ctx = cuda.GpuContext.open(0i32)?
            defer ctx.close()
            let xs: Vec<f32> = [1.0f32, 2.0f32, 3.0f32]
            let buf = cuda.GpuBuf.from_slice(ctx, xs.view_of())?
            defer buf.free()
            // ... launch PTX / NVRTC kernels or cuBLAS sgemm ...
        }
    }
}
```

## Layout
- `cuda/csrc/blood_cuda_shim.c` — Zero-header C shim linking only `libcuda` and `libdl`; lazily `dlopen`s `libnvrtc` and `libcublas`.
- `cuda/cuda.blood` — Safe Blood API (`GpuContext`, `GpuBuf`, `GpuU32Buf`, `GpuModule`, `GpuKernel`, `KernelArgs`, `BlasHandle`, `sgemm*`).
- `cuda/kernels.blood` — Driver-only PTX `saxpy` fallback + NVRTC CUDA C++ ML kernels (`matmul_tiled`, `add_inplace`, `gelu_fwd/bwd`, `embed_fwd/bwd`, `layernorm_fwd/bwd`, `causal_attn_fwd/bwd`, `cross_entropy_fwd_bwd`, `adamw_step`).
- `cuda/cuda_tests.blood` — GPU unit tests.
- `examples/main.blood` — PTX test, `matmul` scaling (`128..2048`), 4-layer 1.32M-param GPT GPU training loop, and 1 GB VRAM parameter sweep.

## Library Discovery
- **Driver API (`libcuda.so.1`):** linked directly; works with only the NVIDIA driver installed.
- **Optional NVRTC & cuBLAS:** discovered automatically via `BLOOD_NVRTC_PATH` / `BLOOD_CUBLAS_PATH`, `BLOOD_CUDA_LIB_DIR`, `CUDA_HOME` / `CUDA_PATH`, system `ld.so` paths, or `/usr/local/cuda/lib64`.

## Running Tests & Benchmarks

```bash
git clone https://github.com/Sourodip-1/blood-cuda.git && cd blood-cuda

# Driver-only tests (no NVRTC/cuBLAS needed)
blood test cuda

# Full tests & benchmarks (using Python's nvidia-* wheels if CUDA Toolkit isn't installed)
NVRTC=$(ls ~/.local/lib/python*/site-packages/nvidia/cuda_nvrtc/lib/libnvrtc.so.* | head -n 1)
CUBLAS=$(ls ~/.local/lib/python*/site-packages/nvidia/cublas/lib/libcublas.so.* | head -n 1)
BLOOD_NVRTC_PATH="$NVRTC" BLOOD_CUBLAS_PATH="$CUBLAS" blood test cuda

BLOOD_CPU=native blood build examples.main --release -o ./examples_gpu
BLOOD_NVRTC_PATH="$NVRTC" BLOOD_CUBLAS_PATH="$CUBLAS" ./examples_gpu
```

## License

[MIT](LICENSE) © 2026 Sourodip Roy
