cmake_minimum_required(VERSION 3.20)
project(AxonRT LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

option(AXONRT_SANITIZERS "Enable AddressSanitizer and UndefinedBehaviorSanitizer" OFF)

find_package(Threads REQUIRED)

# Core library
add_library(axonrt
    src/Matrix.cpp
    src/Ops.cpp
    src/Model.cpp
    src/Tensor3D.cpp
    src/CnnOps.cpp
    src/CnnModel.cpp
    src/MappedFile.cpp
)

target_include_directories(axonrt PUBLIC
    ${CMAKE_CURRENT_SOURCE_DIR}/include
)

target_compile_options(axonrt PRIVATE
    -Wall -Wextra -Wpedantic
)

target_link_libraries(axonrt PUBLIC
    Threads::Threads
)

if(AXONRT_SANITIZERS)
    target_compile_options(axonrt PUBLIC -fsanitize=address,undefined)
    target_link_options(axonrt PUBLIC -fsanitize=address,undefined)
endif()

# Tests
enable_testing()

foreach(test_name IN ITEMS test_matrix test_tensor3d test_ops test_cnn_ops test_model test_mapped_file test_mnist_parity test_cnn_parity)
    add_executable(${test_name} tests/${test_name}.cpp)
    target_link_libraries(${test_name} PRIVATE axonrt)
    add_test(NAME ${test_name} COMMAND ${test_name} WORKING_DIRECTORY ${CMAKE_SOURCE_DIR})
endforeach()

# Benchmarks
add_executable(bench_matmul benchmarks/bench_matmul.cpp)
target_link_libraries(bench_matmul PRIVATE axonrt)

add_executable(bench_conv2d benchmarks/bench_conv2d.cpp)
target_link_libraries(bench_conv2d PRIVATE axonrt)

# Examples
add_executable(alexnet_infer examples/alexnet_infer.cpp)
target_link_libraries(alexnet_infer PRIVATE axonrt)
