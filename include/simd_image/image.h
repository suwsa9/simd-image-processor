#ifndef SIMD_IMAGE_IMAGE_H
#define SIMD_IMAGE_IMAGE_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef struct {
    size_t width;
    size_t height;
    uint8_t *pixels;
} SimdImage;

typedef struct {
    size_t width;
    size_t height;
    const float *weights;
    float divisor;
    float bias;
} SimdKernel;

typedef enum {
    SIMD_BACKEND_AUTO,
    SIMD_BACKEND_SCALAR,
    SIMD_BACKEND_AVX2
} SimdBackend;

/* Initialize images to {0, 0, NULL}; destroy every successfully created image.
   Destinations passed to create, read_pgm, and convolve must be empty. */
int simd_image_create(SimdImage *image, size_t width, size_t height,
                      uint8_t fill, char *error, size_t error_capacity);
void simd_image_destroy(SimdImage *image);
int simd_image_convolve(const SimdImage *input, SimdKernel kernel,
                        SimdBackend backend, SimdImage *output,
                        char *error, size_t error_capacity);
int simd_image_avx2_available(void);

SimdKernel simd_blur_kernel(void);
SimdKernel simd_sharpen_kernel(void);
SimdKernel simd_emboss_kernel(void);

int simd_image_read_pgm(const char *path, SimdImage *image,
                        char *error, size_t error_capacity);
int simd_image_write_pgm(const SimdImage *image, const char *path,
                         char *error, size_t error_capacity);

#ifdef __cplusplus
}
#endif

#endif
