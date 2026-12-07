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

add_executable(test_ops tests/test_ops.cpp)
target_link_libraries(test_ops PRIVATE axonrt)
add_test(NAME test_ops COMMAND test_ops WORKING_DIRECTORY ${CMAKE_SOURCE_DIR})

add_executable(test_mnist_parity tests/test_mnist_parity.cpp)
target_link_libraries(test_mnist_parity PRIVATE axonrt)
add_test(NAME test_mnist_parity COMMAND test_mnist_parity WORKING_DIRECTORY ${CMAKE_SOURCE_DIR})

# Benchmarks
add_executable(bench_matmul benchmarks/bench_matmul.cpp)
target_link_libraries(bench_matmul PRIVATE axonrt)
