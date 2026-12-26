cmake_minimum_required(VERSION 3.21)
# Before project(), which would choose Debug for MSVC.
set(CMAKE_BUILD_TYPE Release CACHE STRING "Build type")
project(orbitquant_native LANGUAGES CXX)

# Builds the libraries that the orbitquant wheel ships in orbitquant/_native.
# They bind through the LibTorch stable ABI, so one build serves every PyTorch
# release from ORBITQUANT_TORCH_TARGET on and every Python version.

option(ORBITQUANT_CUDA "Build the CUDA library" OFF)
set(ORBITQUANT_TORCH_TARGET "2.10" CACHE STRING "Oldest PyTorch release to support")
set(ORBITQUANT_CUDA_ARCHITECTURES "" CACHE STRING
  "GPU generations, in the CMAKE_CUDA_ARCHITECTURES syntax; empty: all that nvcc supports")
set(ORBITQUANT_TORCH_DIR "" CACHE PATH "Directory of the installed torch package")

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_POSITION_INDEPENDENT_CODE ON)
set(CMAKE_CXX_VISIBILITY_PRESET hidden)
set(CMAKE_VISIBILITY_INLINES_HIDDEN ON)
find_package(Threads REQUIRED)
if(MSVC)
  # A mutex of a newer compiler crashes with a Visual C++ runtime older than 14.40.
  add_compile_definitions(_DISABLE_CONSTEXPR_MUTEX_CONSTRUCTOR)
endif()

if(NOT ORBITQUANT_TORCH_DIR)
  find_package(Python3 REQUIRED COMPONENTS Interpreter)
  execute_process(
    COMMAND ${Python3_EXECUTABLE} -c
      "import importlib.util as u; print(u.find_spec('torch').submodule_search_locations[0])"
    OUTPUT_VARIABLE torch_dir OUTPUT_STRIP_TRAILING_WHITESPACE COMMAND_ERROR_IS_FATAL ANY)
  file(TO_CMAKE_PATH "${torch_dir}" ORBITQUANT_TORCH_DIR)
endif()

if(NOT ORBITQUANT_TORCH_TARGET MATCHES "^([0-9]+)\\.([0-9]+)$")
  message(FATAL_ERROR "ORBITQUANT_TORCH_TARGET must look like 2.10")
endif()
math(EXPR torch_target "(${CMAKE_MATCH_1} << 56) | (${CMAKE_MATCH_2} << 48)"
  OUTPUT_FORMAT HEXADECIMAL)

add_library(orbitquant_torch INTERFACE)
target_include_directories(orbitquant_torch SYSTEM INTERFACE ${ORBITQUANT_TORCH_DIR}/include)
target_compile_definitions(orbitquant_torch INTERFACE TORCH_TARGET_VERSION=${torch_target})
target_link_directories(orbitquant_torch INTERFACE ${ORBITQUANT_TORCH_DIR}/lib)

function(orbitquant_library name)
  add_library(${name} SHARED ${ARGN})
  target_link_libraries(${name} PRIVATE orbitquant_torch Threads::Threads)
  set_target_properties(${name} PROPERTIES OUTPUT_NAME ${name} PREFIX "")
  if(APPLE)
    set_target_properties(${name} PROPERTIES
      SUFFIX .dylib BUILD_WITH_INSTALL_RPATH ON INSTALL_RPATH "@loader_path/../../torch/lib")
  elseif(UNIX)
    # The dependency on libtorch must stay even where the linker sees no use of it.
    target_link_options(${name} PRIVATE LINKER:--no-as-needed LINKER:--strip-debug)
  endif()
  install(TARGETS ${name} LIBRARY DESTINATION . RUNTIME DESTINATION .)
endfunction()

set(cpu ${CMAKE_CURRENT_SOURCE_DIR}/orbitquant_packed_matmul_cpu)
orbitquant_library(orbitquant_cpu
  torch-ext/torch_binding.cpp
  ${cpu}/cpu_isa.cpp
  ${cpu}/cpu_msvc_avx2.cpp
  ${cpu}/cpu_pool.cpp
  ${cpu}/cpu_threads.cpp
  ${cpu}/packed_adaln_cpu.cpp
  ${cpu}/packed_matmul_cpu.cpp
  ${cpu}/packed_matmul_neon.cpp
  ${cpu}/packed_matmul_scalar.cpp
  ${cpu}/packed_matmul_x86.cpp
  ${cpu}/packed_matmul_x86_avx512.cpp
  ${cpu}/quantize_activations_cpu.cpp
  ${cpu}/stq_cpu.cpp
  orbitquant_stq/src/stq.cpp)
target_include_directories(orbitquant_cpu PRIVATE torch-ext ${cpu} orbitquant_stq/include)
target_compile_definitions(orbitquant_cpu PRIVATE CPU_KERNEL)
target_link_libraries(orbitquant_cpu PRIVATE torch torch_cpu c10)
if(MSVC)
  # GCC and Clang pick the instruction set per function.
  set_source_files_properties(${cpu}/cpu_msvc_avx2.cpp ${cpu}/packed_matmul_x86.cpp
    PROPERTIES COMPILE_OPTIONS /arch:AVX2)
endif()

if(ORBITQUANT_CUDA)
  set(CMAKE_CUDA_ARCHITECTURES ${ORBITQUANT_CUDA_ARCHITECTURES})
  if(NOT CMAKE_CUDA_ARCHITECTURES)
    # The driver compiles the PTX of 8.0 for generations without machine code here, such as the
    # Jetson modules (8.7 and 11.0), and the PTX of 12.0 for future ones.
    set(CMAKE_CUDA_ARCHITECTURES 70-real 75-real 80 86-real 89-real 90-real 100-real 120)
    find_program(ORBITQUANT_NVCC NAMES nvcc HINTS ENV CUDA_PATH PATH_SUFFIXES bin)
    if(ORBITQUANT_NVCC)
      # Every CUDA release drops old generations and adds new ones.
      execute_process(COMMAND ${ORBITQUANT_NVCC} --list-gpu-arch
        OUTPUT_VARIABLE supported COMMAND_ERROR_IS_FATAL ANY)
      foreach(architecture IN LISTS CMAKE_CUDA_ARCHITECTURES)
        string(REGEX MATCH "^[0-9]+" generation ${architecture})
        if(NOT supported MATCHES "compute_${generation}[^0-9]")
          list(REMOVE_ITEM CMAKE_CUDA_ARCHITECTURES ${architecture})
        endif()
      endforeach()
    endif()
    message(STATUS "GPU generations: ${CMAKE_CUDA_ARCHITECTURES}")
  endif()
  enable_language(CUDA)
  set(CMAKE_CUDA_STANDARD 17)
  set(CMAKE_CUDA_STANDARD_REQUIRED ON)
  # The static runtime keeps the library independent of PyTorch's CUDA version.
  set(CMAKE_CUDA_RUNTIME_LIBRARY Static)
  orbitquant_library(orbitquant_cuda
    torch-ext/torch_binding.cpp
    orbitquant_packed_matmul_cuda/packed_matmul.cu
    orbitquant_packed_matmul_cuda/stq_matmul.cu
    orbitquant_stq/src/rpbh.cu
    orbitquant_stq/src/stq.cpp
    orbitquant_stq/src/stq_product.cu)
  target_include_directories(orbitquant_cuda PRIVATE
    torch-ext orbitquant_stq/include ${CMAKE_CUDA_TOOLKIT_INCLUDE_DIRECTORIES})
  # USE_CUDA opens the CUDA part of the stable headers. Products of 5 bits use the kernel for any
  # width.
  target_compile_definitions(orbitquant_cuda PRIVATE CUDA_KERNEL USE_CUDA
    ORBITQUANT_STQ_PRODUCT_BITS=4)
  find_library(torch_cuda_library torch_cuda PATHS ${ORBITQUANT_TORCH_DIR}/lib NO_DEFAULT_PATH)
  if(NOT torch_cuda_library)
    if(NOT CMAKE_SYSTEM_NAME STREQUAL "Linux")
      message(FATAL_ERROR "The CUDA library needs a CUDA build of PyTorch on this system")
    endif()
    # On Linux only the name of the library is recorded, so a CPU build of
    # PyTorch is enough: link an empty stand-in for libtorch_cuda.so.
    file(WRITE ${CMAKE_CURRENT_BINARY_DIR}/empty.cpp "")
    add_library(torch_cuda SHARED ${CMAKE_CURRENT_BINARY_DIR}/empty.cpp)
  endif()
  target_link_libraries(orbitquant_cuda PRIVATE torch torch_cpu torch_cuda c10)
endif()
