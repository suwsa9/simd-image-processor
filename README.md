# SIMD Image Processing Engine

A compact C11 grayscale image-processing engine with scalar and
runtime-dispatched AVX2 convolution implementations. On CPUs without AVX2
(including Apple silicon), automatic mode uses the scalar implementation.

## Build

```sh
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build
ctest --test-dir build --output-on-failure
```

## Process a PGM image

The CLI reads and writes binary (`P5`) or ASCII (`P2`) grayscale PGM files.
Convolution uses replicated edge pixels and rounds/clamps results to 8-bit.

```sh
./build/simd-image input.pgm output.pgm --filter blur --backend auto
```

Filters are `blur`, `sharpen`, and `emboss`. Backends are `auto`, `scalar`,
and `avx2`; explicitly selecting AVX2 on an unsupported CPU reports an error.

## Benchmark

```sh
./build/simd-image --benchmark --width 1920 --height 1080 \
  --iterations 10 --backend auto
```

The benchmark reports measured throughput for the current machine and build.
Actual speedup depends on CPU, compiler, image dimensions, and filter; the
project does not assume a fixed 4x gain.
