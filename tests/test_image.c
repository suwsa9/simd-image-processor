#include "simd_image/image.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static void require(int condition, const char *message) {
    if (!condition) {
        fprintf(stderr, "FAIL: %s\n", message);
        exit(1);
    }
}

static void test_identity_kernel(void) {
    SimdImage input = {0, 0, NULL};
    SimdImage output = {0, 0, NULL};
    const float weights[] = {0, 0, 0, 0, 1, 0, 0, 0, 0};
    const SimdKernel identity = {3, 3, weights, 1.0f, 0.0f};
    char error[256];
    size_t i;
    size_t x;
    size_t y;
    require(simd_image_create(&input, 13, 7, 0, error, sizeof(error)), error);
    for (i = 0; i < input.width * input.height; ++i) {
        input.pixels[i] = (uint8_t)((i * 37) % 256);
    }
    require(simd_image_convolve(&input, identity, SIMD_BACKEND_SCALAR,
                                &output, error, sizeof(error)), error);
    for (y = 0; y < input.height; ++y) {
        for (x = 0; x < input.width; ++x) {
            const size_t index = y * input.width + x;
            require(output.pixels[index] == input.pixels[index],
                    "identity kernel changed a pixel");
        }
    }
    simd_image_destroy(&input);
    simd_image_destroy(&output);
}

static void check_kernel_parity(const SimdImage *input, SimdKernel kernel) {
    SimdImage scalar = {0, 0, NULL};
    SimdImage automatic = {0, 0, NULL};
    char error[256];
    size_t i;
    const size_t count = input->width * input->height;
    require(simd_image_convolve(input, kernel, SIMD_BACKEND_SCALAR,
                                &scalar, error, sizeof(error)), error);
    require(simd_image_convolve(input, kernel, SIMD_BACKEND_AUTO,
                                &automatic, error, sizeof(error)), error);
    for (i = 0; i < count; ++i) {
        require(scalar.pixels[i] == automatic.pixels[i],
                "automatic backend differs from scalar backend");
    }
    if (simd_image_avx2_available()) {
        SimdImage vector = {0, 0, NULL};
        require(simd_image_convolve(input, kernel, SIMD_BACKEND_AVX2,
                                    &vector, error, sizeof(error)), error);
        for (i = 0; i < count; ++i) {
            require(scalar.pixels[i] == vector.pixels[i],
                    "AVX2 backend differs from scalar backend");
        }
        simd_image_destroy(&vector);
    }
    simd_image_destroy(&scalar);
    simd_image_destroy(&automatic);
}

static void test_backend_parity(void) {
    SimdImage input = {0, 0, NULL};
    char error[256];
    size_t i;
    require(simd_image_create(&input, 37, 19, 0, error, sizeof(error)), error);
    for (i = 0; i < input.width * input.height; ++i) {
        input.pixels[i] = (uint8_t)((i * 73 + i / 7) % 256);
    }
    check_kernel_parity(&input, simd_blur_kernel());
    check_kernel_parity(&input, simd_sharpen_kernel());
    check_kernel_parity(&input, simd_emboss_kernel());
    simd_image_destroy(&input);
}

static void test_invalid_kernel(void) {
    SimdImage input = {0, 0, NULL};
    SimdImage output = {0, 0, NULL};
    const float weights[] = {1, 1, 1, 1};
    const SimdKernel invalid = {2, 2, weights, 1.0f, 0.0f};
    char error[256];
    require(simd_image_create(&input, 3, 3, 0, error, sizeof(error)), error);
    require(!simd_image_convolve(&input, invalid, SIMD_BACKEND_AUTO,
                                 &output, error, sizeof(error)),
            "invalid kernel was accepted");
    require(error[0] != '\0', "invalid kernel did not provide an error");
    simd_image_destroy(&input);
}

static void test_pgm_round_trip_and_ascii_zero(void) {
    const char *binary_path = "simd_image_test_roundtrip.pgm";
    const char *ascii_path = "simd_image_test_ascii.pgm";
    const char *crlf_path = "simd_image_test_crlf.pgm";
    SimdImage input = {0, 0, NULL};
    SimdImage loaded = {0, 0, NULL};
    char error[256];
    size_t i;
    FILE *file;
    require(simd_image_create(&input, 3, 2, 0, error, sizeof(error)), error);
    input.pixels[0] = 0;
    input.pixels[1] = 32;
    input.pixels[2] = 255;
    input.pixels[3] = 17;
    input.pixels[4] = 128;
    input.pixels[5] = 240;
    require(simd_image_write_pgm(&input, binary_path, error, sizeof(error)), error);
    require(simd_image_read_pgm(binary_path, &loaded, error, sizeof(error)), error);
    for (i = 0; i < input.width * input.height; ++i) {
        require(input.pixels[i] == loaded.pixels[i], "binary PGM round trip failed");
    }
    simd_image_destroy(&loaded);
    simd_image_destroy(&input);
    remove(binary_path);

    file = fopen(ascii_path, "w");
    require(file != NULL, "could not create ASCII PGM test file");
    fputs("P2\n# zero-valued pixels are valid\n3 1\n255\n0 127 255\n", file);
    fclose(file);
    require(simd_image_read_pgm(ascii_path, &loaded, error, sizeof(error)), error);
    require(loaded.pixels[0] == 0 && loaded.pixels[1] == 127 &&
            loaded.pixels[2] == 255, "ASCII PGM parsing failed");
    simd_image_destroy(&loaded);
    remove(ascii_path);

    file = fopen(crlf_path, "wb");
    require(file != NULL, "could not create CRLF PGM test file");
    fwrite("P5\r\n2 1\r\n255\r\n", 1, 14, file);
    fputc('\n', file);
    fputc('*', file);
    fclose(file);
    require(simd_image_read_pgm(crlf_path, &loaded, error, sizeof(error)), error);
    require(loaded.pixels[0] == 10 && loaded.pixels[1] == 42,
            "CRLF binary PGM header consumed pixel data");
    simd_image_destroy(&loaded);
    remove(crlf_path);
}

int main(void) {
    test_identity_kernel();
    test_backend_parity();
    test_invalid_kernel();
    test_pgm_round_trip_and_ascii_zero();
    puts("All image engine tests passed");
    return 0;
}
