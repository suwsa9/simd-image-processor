#include "simd_image/image.h"

#include <errno.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

static void print_usage(const char *executable) {
    fprintf(stderr,
            "Usage:\n"
            "  %s <input.pgm> <output.pgm> [--filter blur|sharpen|emboss]"
            " [--backend auto|scalar|avx2]\n"
            "  %s --benchmark [--width N] [--height N] [--iterations N]"
            " [--backend auto|scalar|avx2]\n",
            executable, executable);
}

static int parse_positive(const char *text, size_t *value, const char *name) {
    char *end = NULL;
    unsigned long long parsed;
    if (text == NULL || text[0] == '-' || text[0] == '\0') {
        fprintf(stderr, "error: %s must be a positive integer\n", name);
        return 0;
    }
    errno = 0;
    parsed = strtoull(text, &end, 10);
    if (errno != 0 || end == text || *end != '\0' || parsed == 0 ||
        parsed > SIZE_MAX) {
        fprintf(stderr, "error: %s must be a positive integer\n", name);
        return 0;
    }
    *value = (size_t)parsed;
    return 1;
}

static int parse_backend(const char *text, SimdBackend *backend) {
    if (strcmp(text, "auto") == 0) *backend = SIMD_BACKEND_AUTO;
    else if (strcmp(text, "scalar") == 0) *backend = SIMD_BACKEND_SCALAR;
    else if (strcmp(text, "avx2") == 0) *backend = SIMD_BACKEND_AVX2;
    else {
        fprintf(stderr, "error: unknown backend: %s\n", text);
        return 0;
    }
    return 1;
}

static int parse_filter(const char *text, SimdKernel *kernel) {
    if (strcmp(text, "blur") == 0) *kernel = simd_blur_kernel();
    else if (strcmp(text, "sharpen") == 0) *kernel = simd_sharpen_kernel();
    else if (strcmp(text, "emboss") == 0) *kernel = simd_emboss_kernel();
    else {
        fprintf(stderr, "error: unknown filter: %s\n", text);
        return 0;
    }
    return 1;
}

static int run_benchmark(int argc, char **argv) {
    size_t width = 1920;
    size_t height = 1080;
    size_t iterations = 10;
    size_t i;
    SimdBackend backend = SIMD_BACKEND_AUTO;
    SimdImage input = {0, 0, NULL};
    SimdImage output = {0, 0, NULL};
    SimdKernel kernel = simd_blur_kernel();
    char error[256];
    clock_t start;
    clock_t finish;
    double elapsed;

    for (i = 2; i < (size_t)argc; ++i) {
        const char *option = argv[i];
        const char *value;
        if (i + 1 >= (size_t)argc) {
            fprintf(stderr, "error: missing value for %s\n", option);
            return 1;
        }
        value = argv[++i];
        if (strcmp(option, "--width") == 0) {
            if (!parse_positive(value, &width, "width")) return 1;
        } else if (strcmp(option, "--height") == 0) {
            if (!parse_positive(value, &height, "height")) return 1;
        } else if (strcmp(option, "--iterations") == 0) {
            if (!parse_positive(value, &iterations, "iterations")) return 1;
        } else if (strcmp(option, "--backend") == 0) {
            if (!parse_backend(value, &backend)) return 1;
        } else {
            fprintf(stderr, "error: unknown benchmark option: %s\n", option);
            return 1;
        }
    }

    if (!simd_image_create(&input, width, height, 0, error, sizeof(error))) {
        fprintf(stderr, "error: %s\n", error);
        return 1;
    }
    srand(1);
    for (i = 0; i < width * height; ++i) {
        input.pixels[i] = (uint8_t)(rand() % 256);
    }

    start = clock();
    for (i = 0; i < iterations; ++i) {
        simd_image_destroy(&output);
        if (!simd_image_convolve(&input, kernel, backend, &output,
                                 error, sizeof(error))) {
            fprintf(stderr, "error: %s\n", error);
            simd_image_destroy(&input);
            return 1;
        }
    }
    finish = clock();
    elapsed = (double)(finish - start) / (double)CLOCKS_PER_SEC;
    if (elapsed <= 0.0) elapsed = 1.0 / (double)CLOCKS_PER_SEC;

    printf("backend=%s image=%zux%zu iterations=%zu time=%.6fs throughput=%.2f MP/s\n",
           backend == SIMD_BACKEND_SCALAR ? "scalar" :
               (simd_image_avx2_available() ? "avx2" : "scalar (AVX2 unavailable)"),
           width, height, iterations, elapsed,
           ((double)width * (double)height * (double)iterations) / elapsed / 1000000.0);
    printf("checksum=%u\n", (unsigned int)output.pixels[0]);
    simd_image_destroy(&input);
    simd_image_destroy(&output);
    return 0;
}

int main(int argc, char **argv) {
    char error[256];
    if (argc < 2) {
        print_usage(argv[0]);
        return 2;
    }
    if (strcmp(argv[1], "--benchmark") == 0) {
        return run_benchmark(argc, argv);
    }
    if (argc < 3) {
        print_usage(argv[0]);
        return 2;
    }
    {
        const char *filter_name = "blur";
        SimdBackend backend = SIMD_BACKEND_AUTO;
        SimdKernel kernel;
        SimdImage input = {0, 0, NULL};
        SimdImage output = {0, 0, NULL};
        int i;
        for (i = 3; i < argc; ++i) {
            const char *option = argv[i];
            const char *value;
            if (i + 1 >= argc) {
                fprintf(stderr, "error: missing value for %s\n", option);
                return 1;
            }
            value = argv[++i];
            if (strcmp(option, "--filter") == 0) filter_name = value;
            else if (strcmp(option, "--backend") == 0) {
                if (!parse_backend(value, &backend)) return 1;
            } else {
                fprintf(stderr, "error: unknown option: %s\n", option);
                return 1;
            }
        }
        if (!parse_filter(filter_name, &kernel)) return 1;
        if (!simd_image_read_pgm(argv[1], &input, error, sizeof(error))) {
            fprintf(stderr, "error: %s\n", error);
            return 1;
        }
        if (!simd_image_convolve(&input, kernel, backend, &output,
                                 error, sizeof(error))) {
            fprintf(stderr, "error: %s\n", error);
            simd_image_destroy(&input);
            return 1;
        }
        if (!simd_image_write_pgm(&output, argv[2], error, sizeof(error))) {
            fprintf(stderr, "error: %s\n", error);
            simd_image_destroy(&input);
            simd_image_destroy(&output);
            return 1;
        }
        simd_image_destroy(&input);
        simd_image_destroy(&output);
    }
    return 0;
}
