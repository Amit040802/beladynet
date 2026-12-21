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

if(MSVC)
  add_compile_options(/W4 /permissive-)
else()
  add_compile_options(-Wall -Wextra -Wpedantic)
endif()
if(MINGW)
  # Self-contained executables on Windows (no libstdc++/winpthread DLLs needed).
  add_link_options(-static)
endif()

find_package(Threads REQUIRED)

# ---- Workload trace generator (M1) -----------------------------------------------------
add_library(beladynet_trace STATIC cpp/src/trace.cpp)
target_include_directories(beladynet_trace PUBLIC cpp/include)

add_library(beladynet_workloads STATIC cpp/workloads/workloads.cpp)
target_include_directories(beladynet_workloads PUBLIC cpp/workloads)
target_link_libraries(beladynet_workloads PUBLIC beladynet_trace)

add_executable(beladynet_tracegen cpp/apps/tracegen.cpp)
target_link_libraries(beladynet_tracegen PRIVATE beladynet_workloads)
