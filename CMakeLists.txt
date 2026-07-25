cmake_minimum_required(VERSION 3.24)
project(nixl_ucx_cpp_stream_poc LANGUAGES CXX)

option(NIXL_POC_CONFIGURE_ONLY
       "Validate project configuration without requiring CUDA or NIXL" OFF)
option(BUILD_VLLM_BRIDGE
       "Build the optional Python extension used by the vLLM integration" OFF)

if(NIXL_POC_CONFIGURE_ONLY)
    message(STATUS "Configure-only validation completed")
    return()
endif()

if(NOT DEFINED CMAKE_CUDA_ARCHITECTURES)
    set(CMAKE_CUDA_ARCHITECTURES native)
endif()
enable_language(CUDA)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CUDA_STANDARD 20)
set(CMAKE_CUDA_STANDARD_REQUIRED ON)

find_package(CUDAToolkit REQUIRED)
set(NIXL_ROOT "$ENV{NIXL_CPP_PREFIX}" CACHE PATH
    "NIXL/UCX installation prefix")
find_path(NIXL_INCLUDE_DIR nixl.h
    HINTS "${NIXL_ROOT}/include")
find_library(NIXL_LIBRARY nixl
    HINTS "${NIXL_ROOT}/lib" "${NIXL_ROOT}/lib64"
          "${NIXL_ROOT}/lib/x86_64-linux-gnu")
find_library(NIXL_BUILD_LIBRARY nixl_build
    HINTS "${NIXL_ROOT}/lib" "${NIXL_ROOT}/lib64"
          "${NIXL_ROOT}/lib/x86_64-linux-gnu")

if(NOT NIXL_INCLUDE_DIR OR NOT NIXL_LIBRARY OR NOT NIXL_BUILD_LIBRARY)
    message(FATAL_ERROR "NIXL was not found. Run scripts/build_deps.sh and source scripts/env.sh")
endif()

add_executable(nixl_ucx_stream src/main.cu)
target_include_directories(nixl_ucx_stream PRIVATE "${NIXL_INCLUDE_DIR}")
target_link_libraries(nixl_ucx_stream PRIVATE
    "${NIXL_LIBRARY}" "${NIXL_BUILD_LIBRARY}" CUDA::cudart)
target_compile_options(nixl_ucx_stream PRIVATE
    $<$<COMPILE_LANGUAGE:CXX>:-O3;-Wall;-Wextra;-Wpedantic>
    $<$<COMPILE_LANGUAGE:CUDA>:-O3;--expt-relaxed-constexpr>)
set_target_properties(nixl_ucx_stream PROPERTIES
    BUILD_RPATH "${NIXL_ROOT}/lib;${NIXL_ROOT}/lib64;${NIXL_ROOT}/lib/x86_64-linux-gnu")

if(BUILD_VLLM_BRIDGE)
    find_package(Python3 COMPONENTS Interpreter Development.Module REQUIRED)
    find_package(pybind11 CONFIG REQUIRED)
    pybind11_add_module(nixl_cpp_bridge MODULE src/python_bridge.cpp)
    target_include_directories(nixl_cpp_bridge PRIVATE "${NIXL_INCLUDE_DIR}")
    target_link_libraries(nixl_cpp_bridge PRIVATE
        "${NIXL_LIBRARY}" "${NIXL_BUILD_LIBRARY}")
    target_compile_features(nixl_cpp_bridge PRIVATE cxx_std_20)
    target_compile_options(nixl_cpp_bridge PRIVATE -O3 -Wall -Wextra -Wpedantic)
    set_target_properties(nixl_cpp_bridge PROPERTIES
        BUILD_RPATH "${NIXL_ROOT}/lib;${NIXL_ROOT}/lib64;${NIXL_ROOT}/lib/x86_64-linux-gnu")
endif()
