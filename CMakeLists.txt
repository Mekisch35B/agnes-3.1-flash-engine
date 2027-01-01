cmake_minimum_required(VERSION 3.18)
project(agnes_engine LANGUAGES CXX CUDA)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CUDA_STANDARD 17)
set(CMAKE_CUDA_STANDARD_REQUIRED ON)

# RTX 4070 Super = Ada Lovelace SM89
set(CMAKE_CUDA_ARCHITECTURES 89)

set(CMAKE_CXX_FLAGS "${CMAKE_CXX_FLAGS} -O3 -march=native -pthread -Wall -Wno-unused-function")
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
