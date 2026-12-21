cmake_minimum_required(VERSION 3.16)
project(beladynet LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)
set(CMAKE_EXPORT_COMPILE_COMMANDS ON)
if(NOT CMAKE_BUILD_TYPE)
  set(CMAKE_BUILD_TYPE Release)
endif()

option(BELADYNET_BUILD_TESTS "Build the C++ unit tests (fetches GoogleTest)" ON)

set(CMAKE_RUNTIME_OUTPUT_DIRECTORY ${CMAKE_BINARY_DIR}/bin)

function(beladynet_warnings target)
  if(MSVC)
    target_compile_options(${target} PRIVATE /W4 /permissive-)
  else()
    target_compile_options(${target} PRIVATE -Wall -Wextra -Wpedantic)
  endif()
endfunction()

if(MINGW)
  # Self-contained executables on Windows (no libstdc++/winpthread DLLs needed).
  add_link_options(-static)
endif()

if(NOT MSVC)
  # Strict IEEE float: never fuse a*b+c into an FMA. Compilers that target CPUs with FMA
  # (e.g. GCC 15 on Ubuntu 26.04) would otherwise round once instead of twice, and the
  # int8 inference engine would no longer match the NumPy reference bit for bit.
  add_compile_options(-ffp-contract=off)
endif()

find_package(Threads REQUIRED)

# ---- Workload trace generator ----------------------------------------------------------
add_library(beladynet_trace STATIC cpp/src/trace.cpp)
target_include_directories(beladynet_trace PUBLIC cpp/include)
beladynet_warnings(beladynet_trace)

add_library(beladynet_workloads STATIC cpp/workloads/workloads.cpp)
target_include_directories(beladynet_workloads PUBLIC cpp/workloads)
target_link_libraries(beladynet_workloads PUBLIC beladynet_trace)
beladynet_warnings(beladynet_workloads)

add_executable(beladynet_tracegen cpp/apps/tracegen.cpp)
target_link_libraries(beladynet_tracegen PRIVATE beladynet_workloads)
beladynet_warnings(beladynet_tracegen)

# ---- Cache hierarchy simulator ---------------------------------------------------------
add_library(beladynet_core STATIC
  cpp/src/cache.cpp
  cpp/src/policies.cpp
  cpp/src/policy_factory.cpp
  cpp/src/simulator.cpp
  cpp/src/features.cpp
  cpp/src/dataset.cpp
  cpp/src/model.cpp
  cpp/src/predictive_policy.cpp)
target_link_libraries(beladynet_core PUBLIC beladynet_trace)
beladynet_warnings(beladynet_core)

add_executable(beladynet_sim cpp/apps/sim.cpp cpp/apps/sim_commands.cpp)
target_link_libraries(beladynet_sim PRIVATE beladynet_core Threads::Threads)
beladynet_warnings(beladynet_sim)

# ---- Unit tests (GoogleTest) -----------------------------------------------------------
if(BELADYNET_BUILD_TESTS)
  include(FetchContent)
  FetchContent_Declare(googletest
    URL https://github.com/google/googletest/archive/refs/tags/v1.15.2.tar.gz
    DOWNLOAD_EXTRACT_TIMESTAMP TRUE)
  set(gtest_force_shared_crt ON CACHE BOOL "" FORCE)
  set(INSTALL_GTEST OFF CACHE BOOL "" FORCE)
  FetchContent_MakeAvailable(googletest)

  enable_testing()
  add_executable(beladynet_tests
    cpp/tests/test_cache.cpp
    cpp/tests/test_policies.cpp
    cpp/tests/test_features.cpp
    cpp/tests/test_model.cpp)
  target_link_libraries(beladynet_tests PRIVATE beladynet_core GTest::gtest_main)
  beladynet_warnings(beladynet_tests)
  include(GoogleTest)
  gtest_discover_tests(beladynet_tests)
endif()
