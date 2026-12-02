cmake_minimum_required(VERSION 3.18)
project(mfm LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
if(NOT CMAKE_BUILD_TYPE)
  set(CMAKE_BUILD_TYPE Release)
endif()

option(MFM_BUILD_PYTHON "Build the pybind11 module" ON)
option(MFM_BUILD_DEMO "Build the C++ demo" ON)

find_package(OpenMP)

add_library(mfm_core STATIC
  src/normal.cpp
  src/vol_surface.cpp
  src/gaussian_kernel.cpp
  src/model.cpp
  src/pricers.cpp)
target_include_directories(mfm_core PUBLIC ${CMAKE_CURRENT_SOURCE_DIR}/include)
set_target_properties(mfm_core PROPERTIES POSITION_INDEPENDENT_CODE ON)
target_compile_options(mfm_core PRIVATE $<$<CXX_COMPILER_ID:GNU,Clang>:-Wall -Wextra -O3>)
if(OpenMP_CXX_FOUND)
  target_link_libraries(mfm_core PUBLIC OpenMP::OpenMP_CXX)
endif()

if(MFM_BUILD_DEMO)
  add_executable(mfm_demo examples/demo.cpp)
  target_link_libraries(mfm_demo PRIVATE mfm_core)
endif()

if(MFM_BUILD_PYTHON)
  find_package(Python COMPONENTS Interpreter Development.Module REQUIRED)
  if(NOT pybind11_DIR)
    execute_process(COMMAND ${Python_EXECUTABLE} -m pybind11 --cmakedir
                    OUTPUT_VARIABLE pybind11_DIR OUTPUT_STRIP_TRAILING_WHITESPACE)
  endif()
  find_package(pybind11 CONFIG REQUIRED)
  pybind11_add_module(_mfm python/bindings.cpp)
  target_link_libraries(_mfm PRIVATE mfm_core)
  if(SKBUILD)
    install(TARGETS _mfm DESTINATION mfmodel)
  else()
    set_target_properties(_mfm PROPERTIES LIBRARY_OUTPUT_DIRECTORY
                          ${CMAKE_CURRENT_SOURCE_DIR}/python/mfmodel)
  endif()
endif()
