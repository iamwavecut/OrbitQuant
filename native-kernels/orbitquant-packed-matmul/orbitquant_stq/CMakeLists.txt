cmake_minimum_required(VERSION 3.21)
if(CMAKE_SOURCE_DIR STREQUAL CMAKE_CURRENT_SOURCE_DIR)
  # Before project(), which would choose Debug for MSVC.
  set(CMAKE_BUILD_TYPE Release CACHE STRING "Build type")
endif()
project(orbitquant_stq VERSION 2.5.0 LANGUAGES CXX)

option(ORBITQUANT_STQ_CUDA "Build the CUDA library (target orbitquant::stq_cuda)" OFF)
set(ORBITQUANT_STQ_PRODUCT_BITS 5 CACHE STRING
  "Widest weights with CUDA products of their own, 4 or 5 bits: those of 5 bits are a fifth of the code")
option(ORBITQUANT_STQ_TESTS "Build the tests" ${PROJECT_IS_TOP_LEVEL})
option(ORBITQUANT_STQ_INSTALL "Install the library and its CMake package" ${PROJECT_IS_TOP_LEVEL})

find_package(Threads REQUIRED)
include(GNUInstallDirs)

add_library(orbitquant_stq STATIC src/rpbh.cpp src/stq.cpp)
add_library(orbitquant::stq ALIAS orbitquant_stq)
set_target_properties(orbitquant_stq PROPERTIES EXPORT_NAME stq POSITION_INDEPENDENT_CODE ON)
target_compile_features(orbitquant_stq PUBLIC cxx_std_17)
target_include_directories(orbitquant_stq PUBLIC
  $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>
  $<INSTALL_INTERFACE:${CMAKE_INSTALL_INCLUDEDIR}>)
target_link_libraries(orbitquant_stq PRIVATE Threads::Threads)
set(targets orbitquant_stq)

if(ORBITQUANT_STQ_CUDA)
  if(PROJECT_IS_TOP_LEVEL AND NOT CMAKE_CUDA_ARCHITECTURES AND "$ENV{CUDAARCHS}" STREQUAL "")
    # The kernel for many rows needs 8.0, and the default of nvcc is older. The driver compiles the
    # PTX of 8.0 for newer GPUs.
    set(CMAKE_CUDA_ARCHITECTURES 75-real 80)
  endif()
  enable_language(CUDA)
  find_package(CUDAToolkit REQUIRED)
  add_library(orbitquant_stq_cuda STATIC
    src/rpbh.cu src/stq_cuda.cu src/stq_product.cu)
  add_library(orbitquant::stq_cuda ALIAS orbitquant_stq_cuda)
  set_target_properties(orbitquant_stq_cuda PROPERTIES
    EXPORT_NAME stq_cuda POSITION_INDEPENDENT_CODE ON)
  target_compile_features(orbitquant_stq_cuda PUBLIC cxx_std_17 cuda_std_17)
  target_compile_definitions(orbitquant_stq_cuda PRIVATE
    ORBITQUANT_STQ_PRODUCT_BITS=${ORBITQUANT_STQ_PRODUCT_BITS})
  # The runtime of the project's own CUDA code: its choice, or what nvcc links by default.
  set(cuda_runtime "${CMAKE_CUDA_RUNTIME_LIBRARY}")
  if(NOT cuda_runtime)
    set(cuda_runtime "${CMAKE_CUDA_RUNTIME_LIBRARY_DEFAULT}")
  endif()
  string(TOUPPER "${cuda_runtime}" cuda_runtime)
  if(cuda_runtime STREQUAL "STATIC")
    set(cuda_runtime CUDA::cudart_static)
  else()
    set(cuda_runtime CUDA::cudart)
  endif()
  target_link_libraries(orbitquant_stq_cuda PUBLIC orbitquant_stq ${cuda_runtime})
  list(APPEND targets orbitquant_stq_cuda)
endif()

if(ORBITQUANT_STQ_TESTS)
  enable_testing()
  add_executable(orbitquant_stq_test tests/test_stq.cpp)
  target_link_libraries(orbitquant_stq_test PRIVATE orbitquant_stq)
  add_test(NAME orbitquant_stq COMMAND orbitquant_stq_test)
  if(ORBITQUANT_STQ_CUDA)
    add_executable(orbitquant_stq_cuda_test tests/test_stq_cuda.cpp)
    target_link_libraries(orbitquant_stq_cuda_test PRIVATE orbitquant_stq_cuda)
    add_test(NAME orbitquant_stq_cuda COMMAND orbitquant_stq_cuda_test)
    add_executable(orbitquant_stq_tile_test tests/test_stq_tile.cu)
    target_link_libraries(orbitquant_stq_tile_test PRIVATE orbitquant_stq_cuda)
    add_test(NAME orbitquant_stq_tile COMMAND orbitquant_stq_tile_test)
  endif()
endif()

if(ORBITQUANT_STQ_INSTALL)
  include(CMakePackageConfigHelpers)
  set(package_dir ${CMAKE_INSTALL_LIBDIR}/cmake/orbitquant_stq)
  install(TARGETS ${targets} EXPORT orbitquant_stq_targets)
  install(DIRECTORY include/ DESTINATION ${CMAKE_INSTALL_INCLUDEDIR})
  install(EXPORT orbitquant_stq_targets NAMESPACE orbitquant:: DESTINATION ${package_dir})
  configure_package_config_file(cmake/orbitquant_stq-config.cmake.in orbitquant_stq-config.cmake
    INSTALL_DESTINATION ${package_dir})
  write_basic_package_version_file(orbitquant_stq-config-version.cmake
    COMPATIBILITY SameMajorVersion)
  install(FILES ${CMAKE_CURRENT_BINARY_DIR}/orbitquant_stq-config.cmake
                ${CMAKE_CURRENT_BINARY_DIR}/orbitquant_stq-config-version.cmake
          DESTINATION ${package_dir})
  install(FILES LICENSE NOTICE DESTINATION ${CMAKE_INSTALL_DATADIR}/licenses/orbitquant_stq)
endif()
