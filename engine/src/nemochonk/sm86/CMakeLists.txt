# Standalone SM86 engine for native Nano safetensors.
cmake_minimum_required(VERSION 3.24)

# Standalone vs parent Strata engine/CMakeLists.txt detection
if(CMAKE_SOURCE_DIR STREQUAL CMAKE_CURRENT_SOURCE_DIR)
  set(_nc_standalone ON)
  project(strata_nemochonk LANGUAGES CXX)
else()
  set(_nc_standalone OFF)
endif()

set(NEMOCHONK_VERSION "0.1.83" CACHE STRING "Native SM86 engine version")

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CUDA_STANDARD 17)
set(CMAKE_CUDA_STANDARD_REQUIRED ON)

# Strata #585: link shared CUDA runtime on MSVC to prevent LNK2005 duplicate cudart symbols in CUDA 12/13
if(MSVC AND NOT DEFINED CMAKE_CUDA_RUNTIME_LIBRARY)
  set(CMAKE_CUDA_RUNTIME_LIBRARY Shared)
endif()

set(CMAKE_CUDA_ARCHITECTURES "86" CACHE STRING "Nano SM86 target")
enable_language(CUDA)
find_package(Threads REQUIRED)
find_package(CUDAToolkit REQUIRED)

get_filename_component(_engine_root "${CMAKE_CURRENT_SOURCE_DIR}/../../.." ABSOLUTE)

set(_nc_is_x86 OFF)
if(CMAKE_SYSTEM_PROCESSOR MATCHES "^(x86_64|AMD64|amd64|x86|i686)$")
  set(_nc_is_x86 ON)
endif()

set(_nc_core_srcs
  nc_cpu_mxfp4.cpp
  nc_kernels.cu
  nc_engine.cu
)
if(_nc_is_x86)
  list(APPEND _nc_core_srcs nc_cpu_mxfp4_avx2.cpp)
endif()

# Compile Strata native sk_codecs.cpp directly (matches engine/src/ling32/CMakeLists.txt; keeps check_isa_guard 0-violation clean!)
list(APPEND _nc_core_srcs ${_engine_root}/src/quant/sk_codecs.cpp)

include(../ncx/zstd.cmake)
add_library(nemochonk_core STATIC ${_nc_core_srcs} ../ncx/ncx_pack.cpp)
target_link_libraries(nemochonk_core PRIVATE ncx_zstd)
target_include_directories(nemochonk_core PUBLIC
  ${CMAKE_CURRENT_SOURCE_DIR}
  ${_engine_root}/include
  ${_engine_root}
)
target_link_libraries(nemochonk_core PUBLIC
  CUDA::cudart
  CUDA::cublas
  Threads::Threads
)

# Per-TU SIMD flags (baseline ISA on nc_cpu_mxfp4.cpp for zero-SIGILL startup; AVX2+FMA isolated in nc_cpu_mxfp4_avx2.cpp)
if(_nc_is_x86)
  target_compile_definitions(nemochonk_core PRIVATE NC_HAVE_AVX2_TU=1)
  if(MSVC)
    set_source_files_properties(nc_cpu_mxfp4_avx2.cpp PROPERTIES COMPILE_OPTIONS "/arch:AVX2")
    set_source_files_properties(${_engine_root}/src/quant/sk_codecs.cpp PROPERTIES COMPILE_OPTIONS "/arch:AVX2")
  else()
    set_source_files_properties(nc_cpu_mxfp4_avx2.cpp PROPERTIES COMPILE_OPTIONS "-O3;-mavx2;-mfma;-mf16c")
    set_source_files_properties(${_engine_root}/src/quant/sk_codecs.cpp PROPERTIES COMPILE_OPTIONS "-O3;-mavx2;-mfma;-mf16c")
  endif()
endif()

option(NEMOCHONK_PTXAS_VERBOSE "Pass --ptxas-options=-v to nvcc to inspect register usage and spills" OFF)
target_compile_options(nemochonk_core PRIVATE
  $<$<COMPILE_LANGUAGE:CUDA>:-O3 --use_fast_math --expt-relaxed-constexpr>
  $<$<AND:$<COMPILE_LANGUAGE:CUDA>,$<BOOL:${NEMOCHONK_PTXAS_VERBOSE}>>:--ptxas-options=-v>
  $<$<AND:$<COMPILE_LANGUAGE:CXX>,$<NOT:$<CXX_COMPILER_ID:MSVC>>>:-O3>
)

if(MSVC)
  set_target_properties(nemochonk_core PROPERTIES CUDA_RUNTIME_LIBRARY Shared)
endif()

add_executable(strata-nemochonk nc_main.cpp ../ncx/ncx_vision.cu ../ncx/ncx_vision_img.cpp)
target_include_directories(strata-nemochonk PRIVATE ${_engine_root}/third_party/stb)
target_compile_definitions(strata-nemochonk PRIVATE NC_NATIVE_VISION)
target_compile_options(strata-nemochonk PRIVATE $<$<COMPILE_LANGUAGE:CUDA>:-O3 --expt-relaxed-constexpr>)
target_compile_definitions(strata-nemochonk PRIVATE NEMOCHONK_VERSION="${NEMOCHONK_VERSION}")
target_link_libraries(strata-nemochonk PRIVATE nemochonk_core)
if(MSVC)
  set_target_properties(strata-nemochonk PROPERTIES CUDA_RUNTIME_LIBRARY Shared)
endif()
if(COMMAND strata_utf8_manifest)
  strata_utf8_manifest(strata-nemochonk)
elseif(MSVC AND _nc_standalone)
  target_sources(strata-nemochonk PRIVATE "${_engine_root}/cmake/strata-utf8.manifest")
endif()

add_executable(nc_unit_test nc_unit_test.cpp)
target_link_libraries(nc_unit_test PRIVATE nemochonk_core)
if(MSVC)
  set_target_properties(nc_unit_test PROPERTIES CUDA_RUNTIME_LIBRARY Shared)
endif()

if(CMAKE_SYSTEM_NAME STREQUAL "Linux")
  add_executable(nc_tp_probe nc_tp_probe.cu)
  target_link_libraries(nc_tp_probe PRIVATE CUDA::cudart)
  add_dependencies(strata-nemochonk nc_tp_probe)
  add_executable(nc_tp_bench EXCLUDE_FROM_ALL nc_tp_bench.cu)
  target_link_libraries(nc_tp_bench PRIVATE CUDA::cudart)
  add_dependencies(nc_tp_bench nc_tp_probe)
endif()
