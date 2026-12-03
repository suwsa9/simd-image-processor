#include "simd_image/image.h"

#include <ctype.h>
#include <errno.h>
#include <limits.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#if (defined(__x86_64__) || defined(__i386__)) && \
    (defined(__GNUC__) || defined(__clang__))
#include <immintrin.h>
#define SIMD_IMAGE_X86_TARGETS 1
#define SIMD_IMAGE_AVX2_TARGET __attribute__((target("avx2")))
#else
#define SIMD_IMAGE_X86_TARGETS 0
#define SIMD_IMAGE_AVX2_TARGET
#endif

static void set_error(char *error, size_t capacity, const char *message) {
    if (error != NULL && capacity > 0) {
        (void)snprintf(error, capacity, "%s", message);
    }
}

static void set_path_error(char *error, size_t capacity, const char *prefix,
                           const char *path) {
    if (error != NULL && capacity > 0) {
        (void)snprintf(error, capacity, "%s: %s", prefix, path);
    }
}

static int image_area(size_t width, size_t height, size_t *area) {
    if (width == 0 || height == 0 || width > SIZE_MAX / height) {
        return 0;
    }
    *area = width * height;
    return 1;
}

static int valid_image(const SimdImage *image) {
    size_t area;
    return image != NULL && image->pixels != NULL &&
           image_area(image->width, image->height, &area);
}

static int valid_kernel(SimdKernel kernel) {
    size_t count;
    size_t i;
    if (kernel.width == 0 || kernel.height == 0 ||
        kernel.width % 2 == 0 || kernel.height % 2 == 0 ||
        kernel.width > SIZE_MAX / kernel.height || kernel.weights == NULL ||
        kernel.divisor == 0.0f || !isfinite(kernel.divisor) ||
        !isfinite(kernel.bias)) {
        return 0;
    }
    count = kernel.width * kernel.height;
    for (i = 0; i < count; ++i) {
        if (!isfinite(kernel.weights[i])) {
            return 0;
        }
    }
    return 1;
}

static uint8_t to_pixel(float value) {
    if (value <= 0.0f) return 0;
    if (value >= 255.0f) return 255;
    return (uint8_t)floorf(value + 0.5f);
}

static size_t clamp_coordinate(ptrdiff_t value, size_t limit) {
    if (value < 0) return 0;
    if ((size_t)value >= limit) return limit - 1;
    return (size_t)value;
}

static uint8_t convolve_pixel(const SimdImage *input, SimdKernel kernel,
                              size_t x, size_t y) {
    const ptrdiff_t radius_x = (ptrdiff_t)(kernel.width / 2);
    const ptrdiff_t radius_y = (ptrdiff_t)(kernel.height / 2);
    float sum = 0.0f;
    ptrdiff_t ky;
    for (ky = -radius_y; ky <= radius_y; ++ky) {
        const size_t sample_y = clamp_coordinate((ptrdiff_t)y + ky, input->height);
        ptrdiff_t kx;
        for (kx = -radius_x; kx <= radius_x; ++kx) {
            const size_t sample_x = clamp_coordinate((ptrdiff_t)x + kx, input->width);
            const size_t weight_index =
                (size_t)(ky + radius_y) * kernel.width + (size_t)(kx + radius_x);
            sum += input->pixels[sample_y * input->width + sample_x] *
                   kernel.weights[weight_index];
        }
    }
    return to_pixel(sum / kernel.divisor + kernel.bias);
}

static void convolve_scalar(const SimdImage *input, SimdKernel kernel,
                            SimdImage *output) {
    size_t y;
    for (y = 0; y < input->height; ++y) {
        size_t x;
        for (x = 0; x < input->width; ++x) {
            output->pixels[y * input->width + x] =
                convolve_pixel(input, kernel, x, y);
        }
    }
}

#if SIMD_IMAGE_X86_TARGETS
SIMD_IMAGE_AVX2_TARGET
static void convolve_row_avx2(const SimdImage *input, SimdKernel kernel,
                              SimdImage *output, size_t y) {
    const size_t radius_x = kernel.width / 2;
    const ptrdiff_t radius_y = (ptrdiff_t)(kernel.height / 2);
    const size_t interior_end = input->width - radius_x;
    const __m256 divisor = _mm256_set1_ps(kernel.divisor);
    const __m256 bias = _mm256_set1_ps(kernel.bias);
    const __m256 zero = _mm256_setzero_ps();
    const __m256 max_value = _mm256_set1_ps(255.0f);
    size_t x = radius_x;

    for (; x + 7 < interior_end; x += 8) {
        __m256 sum = zero;
        ptrdiff_t ky;
        for (ky = -radius_y; ky <= radius_y; ++ky) {
            const size_t sample_y =
                clamp_coordinate((ptrdiff_t)y + ky, input->height);
            size_t kx;
            for (kx = 0; kx < kernel.width; ++kx) {
                const size_t sample_x = x + kx - radius_x;
                const __m128i bytes = _mm_loadl_epi64(
                    (const __m128i *)(input->pixels + sample_y * input->width + sample_x));
                const __m256i ints = _mm256_cvtepu8_epi32(bytes);
                const __m256 pixels = _mm256_cvtepi32_ps(ints);
                const float weight =
                    kernel.weights[(size_t)(ky + radius_y) * kernel.width + kx];
                sum = _mm256_add_ps(
                    sum, _mm256_mul_ps(pixels, _mm256_set1_ps(weight)));
            }
        }

        __m256 value = _mm256_add_ps(_mm256_div_ps(sum, divisor), bias);
        value = _mm256_min_ps(_mm256_max_ps(value, zero), max_value);
        value = _mm256_add_ps(value, _mm256_set1_ps(0.5f));
        {
            const __m256i rounded = _mm256_cvttps_epi32(value);
            const __m128i low = _mm256_castsi256_si128(rounded);
            const __m128i high = _mm256_extracti128_si256(rounded, 1);
            const __m128i packed16 = _mm_packus_epi32(low, high);
            const __m128i packed8 = _mm_packus_epi16(packed16, _mm_setzero_si128());
            _mm_storel_epi64((__m128i *)(output->pixels + y * input->width + x),
                             packed8);
        }
    }

    for (; x < interior_end; ++x) {
        output->pixels[y * input->width + x] =
            convolve_pixel(input, kernel, x, y);
    }
}

SIMD_IMAGE_AVX2_TARGET
static void convolve_avx2(const SimdImage *input, SimdKernel kernel,
                          SimdImage *output) {
    const size_t radius_x = kernel.width / 2;
    size_t y;
    for (y = 0; y < input->height; ++y) {
        size_t x;
        for (x = 0; x < radius_x && x < input->width; ++x) {
            output->pixels[y * input->width + x] =
                convolve_pixel(input, kernel, x, y);
        }
        if (input->width > radius_x * 2) {
            convolve_row_avx2(input, kernel, output, y);
        }
        for (x = input->width > radius_x ? input->width - radius_x : 0;
             x < input->width; ++x) {
            output->pixels[y * input->width + x] =
                convolve_pixel(input, kernel, x, y);
        }
    }
}
#endif

int simd_image_create(SimdImage *image, size_t width, size_t height,
                      uint8_t fill, char *error, size_t error_capacity) {
    size_t area;
    if (image == NULL) {
        set_error(error, error_capacity, "image destination is null");
        return 0;
    }
    image->width = 0;
    image->height = 0;
    image->pixels = NULL;
    if (!image_area(width, height, &area)) {
        set_error(error, error_capacity, "image dimensions must be nonzero and fit in memory");
        return 0;
    }
    image->pixels = (uint8_t *)malloc(area);
    if (image->pixels == NULL) {
        set_error(error, error_capacity, "could not allocate image pixels");
        return 0;
    }
    memset(image->pixels, fill, area);
    image->width = width;
    image->height = height;
    return 1;
}

void simd_image_destroy(SimdImage *image) {
    if (image != NULL) {
        free(image->pixels);
        image->pixels = NULL;
        image->width = 0;
        image->height = 0;
    }
}

int simd_image_avx2_available(void) {
#if SIMD_IMAGE_X86_TARGETS
    return __builtin_cpu_supports("avx2") != 0;
#else
    return 0;
#endif
}

int simd_image_convolve(const SimdImage *input, SimdKernel kernel,
                        SimdBackend backend, SimdImage *output,
                        char *error, size_t error_capacity) {
    if (!valid_image(input)) {
        set_error(error, error_capacity, "input image is invalid");
        return 0;
    }
    if (!valid_kernel(kernel)) {
        set_error(error, error_capacity, "kernel must have odd dimensions, valid weights, and a nonzero divisor");
        return 0;
    }
    if (output == NULL || output == input ||
        output->pixels != NULL || output->width != 0 || output->height != 0) {
        set_error(error, error_capacity, "output must be a distinct, empty image");
        return 0;
    }
    if (backend != SIMD_BACKEND_AUTO && backend != SIMD_BACKEND_SCALAR &&
        backend != SIMD_BACKEND_AVX2) {
        set_error(error, error_capacity, "unknown processing backend");
        return 0;
    }
    if (backend == SIMD_BACKEND_AVX2 && !simd_image_avx2_available()) {
        set_error(error, error_capacity, "AVX2 was requested but is not available on this CPU");
        return 0;
    }
    if (!simd_image_create(output, input->width, input->height, 0,
                           error, error_capacity)) {
        return 0;
    }
#if SIMD_IMAGE_X86_TARGETS
    if (backend != SIMD_BACKEND_SCALAR && simd_image_avx2_available()) {
        convolve_avx2(input, kernel, output);
        return 1;
    }
#else
    (void)backend;
#endif
    convolve_scalar(input, kernel, output);
    return 1;
}

SimdKernel simd_blur_kernel(void) {
    static const float weights[] = {1, 1, 1, 1, 1, 1, 1, 1, 1};
    const SimdKernel kernel = {3, 3, weights, 9.0f, 0.0f};
    return kernel;
}

SimdKernel simd_sharpen_kernel(void) {
    static const float weights[] = {0, -1, 0, -1, 5, -1, 0, -1, 0};
    const SimdKernel kernel = {3, 3, weights, 1.0f, 0.0f};
    return kernel;
}

SimdKernel simd_emboss_kernel(void) {
    static const float weights[] = {-2, -1, 0, -1, 1, 1, 0, 1, 2};
    const SimdKernel kernel = {3, 3, weights, 1.0f, 128.0f};
    return kernel;
}

static int next_pgm_token(FILE *file, char *token, size_t capacity) {
    int ch;
    size_t length = 0;
    if (capacity < 2) return 0;
    for (;;) {
        ch = fgetc(file);
        if (ch == EOF) return 0;
        if (ch == '#') {
            do {
                ch = fgetc(file);
            } while (ch != '\n' && ch != EOF);
        } else if (!isspace((unsigned char)ch)) {
            break;
        }
    }
    do {
        if (length + 1 >= capacity) return 0;
        token[length++] = (char)ch;
        ch = fgetc(file);
    } while (ch != EOF && !isspace((unsigned char)ch));
    if (ch == '\r') {
        const int next = fgetc(file);
        if (next != '\n' && next != EOF) {
            (void)ungetc(next, file);
        }
    }
    token[length] = '\0';
    return 1;
}

static int parse_pgm_number(const char *token, unsigned long *value,
                           int allow_zero) {
    char *end = NULL;
    unsigned long parsed;
    if (token[0] == '-' || token[0] == '\0') return 0;
    errno = 0;
    parsed = strtoul(token, &end, 10);
    if (errno != 0 || end == token || *end != '\0' ||
        (!allow_zero && parsed == 0)) {
        return 0;
    }
    *value = parsed;
    return 1;
}

int simd_image_read_pgm(const char *path, SimdImage *image,
                        char *error, size_t error_capacity) {
    FILE *file;
    char token[64];
    unsigned long width, height, maximum;
    size_t count, i;
    int ascii;
    SimdImage result = {0, 0, NULL};

    if (path == NULL || image == NULL) {
        set_error(error, error_capacity, "input path or image destination is null");
        return 0;
    }
    if (image->pixels != NULL || image->width != 0 || image->height != 0) {
        set_error(error, error_capacity, "PGM image destination must be empty");
        return 0;
    }
    file = fopen(path, "rb");
    if (file == NULL) {
        set_path_error(error, error_capacity, "cannot open input image", path);
        return 0;
    }
    if (!next_pgm_token(file, token, sizeof(token)) ||
        (strcmp(token, "P5") != 0 && strcmp(token, "P2") != 0)) {
        set_error(error, error_capacity, "unsupported PGM format (expected P5 or P2)");
        fclose(file);
        return 0;
    }
    ascii = strcmp(token, "P2") == 0;
    if (!next_pgm_token(file, token, sizeof(token)) ||
        !parse_pgm_number(token, &width, 0) || width > SIZE_MAX ||
        !next_pgm_token(file, token, sizeof(token)) ||
        !parse_pgm_number(token, &height, 0) || height > SIZE_MAX ||
        !next_pgm_token(file, token, sizeof(token)) ||
        !parse_pgm_number(token, &maximum, 0) || maximum > 65535) {
        set_error(error, error_capacity, "invalid PGM dimensions or maximum value");
        fclose(file);
        return 0;
    }
    if (!image_area((size_t)width, (size_t)height, &count) ||
        !simd_image_create(&result, (size_t)width, (size_t)height, 0,
                           error, error_capacity)) {
        fclose(file);
        return 0;
    }

    for (i = 0; i < count; ++i) {
        unsigned long sample;
        if (ascii) {
            if (!next_pgm_token(file, token, sizeof(token)) ||
                !parse_pgm_number(token, &sample, 1)) {
                set_error(error, error_capacity, "invalid or missing ASCII PGM pixel");
                goto fail;
            }
        } else if (maximum < 256) {
            const int byte = fgetc(file);
            if (byte == EOF) {
                set_error(error, error_capacity, "truncated PGM pixel data");
                goto fail;
            }
            sample = (unsigned long)byte;
        } else {
            const int high = fgetc(file);
            const int low = fgetc(file);
            if (high == EOF || low == EOF) {
                set_error(error, error_capacity, "truncated PGM pixel data");
                goto fail;
            }
            sample = ((unsigned long)high << 8) | (unsigned long)low;
        }
        if (sample > maximum) {
            set_error(error, error_capacity, "PGM pixel exceeds declared maximum value");
            goto fail;
        }
        result.pixels[i] =
            (uint8_t)((sample * 255UL + maximum / 2) / maximum);
    }
    fclose(file);
    *image = result;
    return 1;

fail:
    simd_image_destroy(&result);
    fclose(file);
    return 0;
}

int simd_image_write_pgm(const SimdImage *image, const char *path,
                         char *error, size_t error_capacity) {
    FILE *file;
    size_t count;
    int failed;
    if (!valid_image(image) || path == NULL) {
        set_error(error, error_capacity, "output image or path is invalid");
        return 0;
    }
    file = fopen(path, "wb");
    if (file == NULL) {
        set_path_error(error, error_capacity, "cannot open output image", path);
        return 0;
    }
    count = image->width * image->height;
    failed = fprintf(file, "P5\n%zu %zu\n255\n", image->width, image->height) < 0 ||
             fwrite(image->pixels, 1, count, file) != count;
    if (fclose(file) != 0) failed = 1;
    if (failed) {
        set_path_error(error, error_capacity, "failed while writing output image", path);
        return 0;
    }
    return 1;
}
