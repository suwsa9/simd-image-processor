cmake_minimum_required(VERSION 3.16)
project(simd_image_engine VERSION 1.0.0 LANGUAGES C)

option(SIMD_IMAGE_BUILD_TESTS "Build the image engine tests" ON)

add_library(simd_image src/image.c)
target_include_directories(simd_image PUBLIC include)
target_compile_features(simd_image PUBLIC c_std_11)

if(MSVC)
    target_compile_options(simd_image PRIVATE /W4 /permissive-)
else()
    target_compile_options(simd_image PRIVATE -Wall -Wextra -Wpedantic)
endif()

add_executable(simd-image src/main.c)
target_link_libraries(simd-image PRIVATE simd_image)

if(SIMD_IMAGE_BUILD_TESTS)
    enable_testing()
    add_executable(simd_image_tests tests/test_image.c)
    target_link_libraries(simd_image_tests PRIVATE simd_image)
    add_test(NAME simd_image_tests COMMAND simd_image_tests)
endif()
