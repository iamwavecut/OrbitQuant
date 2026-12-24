cmake_minimum_required(VERSION 3.21)
if(CMAKE_SOURCE_DIR STREQUAL CMAKE_CURRENT_SOURCE_DIR)
  # Before project(), which would choose Debug for MSVC.
  set(CMAKE_BUILD_TYPE Release CACHE STRING "Build type")
endif()
project(orbitquant_stq VERSION 1.0.0 LANGUAGES CXX)

option(ORBITQUANT_STQ_CUDA "Build the CUDA codec (target orbitquant::stq_cuda)" OFF)
option(ORBITQUANT_STQ_TESTS "Build the tests" ${PROJECT_IS_TOP_LEVEL})
option(ORBITQUANT_STQ_INSTALL "Install the library and its CMake package" ${PROJECT_IS_TOP_LEVEL})

find_package(Threads REQUIRED)
include(GNUInstallDirs)

add_library(orbitquant_stq STATIC src/stq.cpp)
add_library(orbitquant::stq ALIAS orbitquant_stq)
set_target_properties(orbitquant_stq PROPERTIES EXPORT_NAME stq POSITION_INDEPENDENT_CODE ON)
target_compile_features(orbitquant_stq PUBLIC cxx_std_17)
target_include_directories(orbitquant_stq PUBLIC
  $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>
  $<INSTALL_INTERFACE:${CMAKE_INSTALL_INCLUDEDIR}>)
target_link_libraries(orbitquant_stq PRIVATE Threads::Threads)
set(targets orbitquant_stq)

if(ORBITQUANT_STQ_CUDA)
  enable_language(CUDA)
  find_package(CUDAToolkit REQUIRED)
  add_library(orbitquant_stq_cuda STATIC src/stq_cuda.cu)
  add_library(orbitquant::stq_cuda ALIAS orbitquant_stq_cuda)
  set_target_properties(orbitquant_stq_cuda PROPERTIES
    EXPORT_NAME stq_cuda POSITION_INDEPENDENT_CODE ON)
  target_compile_features(orbitquant_stq_cuda PUBLIC cxx_std_17 cuda_std_17)
  target_link_libraries(orbitquant_stq_cuda PUBLIC orbitquant_stq CUDA::cudart)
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
