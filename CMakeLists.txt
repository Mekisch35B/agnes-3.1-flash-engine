cmake_minimum_required(VERSION 3.18)
project(agnes_engine VERSION 0.1.0 LANGUAGES CXX CUDA)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CUDA_STANDARD 17)
set(CMAKE_CUDA_STANDARD_REQUIRED ON)

# Target the GPU(s) on the build machine by default (CMake 3.24+).
# Override for a portable binary, e.g. -DCMAKE_CUDA_ARCHITECTURES="86;89".
if(NOT DEFINED CMAKE_CUDA_ARCHITECTURES)
    if(CMAKE_VERSION VERSION_GREATER_EQUAL "3.24")
        set(CMAKE_CUDA_ARCHITECTURES native CACHE STRING "CUDA GPU architectures to build for")
    else()
        set(CMAKE_CUDA_ARCHITECTURES 89 CACHE STRING "CUDA GPU architectures to build for")
    endif()
endif()

# The kernels use __dp4a, so SM 61 (Pascal) is the minimum CUDA architecture.
foreach(arch IN LISTS CMAKE_CUDA_ARCHITECTURES)
    string(REGEX MATCH "^[0-9]+" arch_num "${arch}")
    if(NOT arch_num STREQUAL "" AND arch_num LESS 61)
        message(FATAL_ERROR "CUDA architecture ${arch} is not supported. SM 61 or higher is required (__dp4a).")
    endif()
endforeach()

option(AGNES_NATIVE "Optimize for the build machine CPU (-march=native)" ON)
if(AGNES_NATIVE)
    set(AGNES_CPU_FLAGS -march=native)
else()
    set(AGNES_CPU_FLAGS "")
endif()

set(CMAKE_CXX_FLAGS "${CMAKE_CXX_FLAGS} -O3 ${AGNES_CPU_FLAGS} -pthread -Wall -Wno-unused-function")
set(CMAKE_CUDA_FLAGS "${CMAKE_CUDA_FLAGS} -O3 --use_fast_math -Xcompiler -fPIC,-pthread")

find_package(Threads REQUIRED)
find_package(CUDAToolkit REQUIRED)

# 1. Offline multi-threaded safetensors packer (pure C++20, zero GPU needed)
add_executable(agnes-pack src/packer.cpp)
target_include_directories(agnes-pack PRIVATE src)
target_link_libraries(agnes-pack PRIVATE Threads::Threads)

# 2. Core engine library (CUDA + C++20)
add_library(agnes_core STATIC
    src/tokenizer.cpp
    src/chat_encoder.cpp
    src/multimodal.cpp
    src/expert_reader.cpp
    src/ngram_store.cpp
    src/residency.cpp
    src/kernels.cu
    src/vision.cpp
    src/engine.cpp
    src/http_server.cpp
)
target_include_directories(agnes_core PUBLIC src)
target_link_libraries(agnes_core PUBLIC Threads::Threads CUDA::cudart CUDA::cublas)

# 3. Server binary
add_executable(agnes-server src/main.cpp)
target_link_libraries(agnes-server PRIVATE agnes_core)

# 4. Unit tests & microbenchmarks
add_executable(agnes-tests src/tests.cpp)
target_link_libraries(agnes-tests PRIVATE agnes_core)
# Keep assert() active in release builds: the tests use it for all checks.
target_compile_options(agnes-tests PRIVATE -UNDEBUG)

install(TARGETS agnes-server agnes-pack agnes-tests RUNTIME DESTINATION bin)
