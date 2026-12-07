cmake_minimum_required(VERSION 3.16)
project(a1_v2_sim2sim LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

# Pass -DMUJOCO_DIR=/path/to/mujoco-3.15.0 -DONNXRUNTIME_DIR=/path/to/onnxruntime-linux-x64
set(MUJOCO_DIR "" CACHE PATH "Path to MuJoCo C SDK root (contains include/ and lib/)")
set(ONNXRUNTIME_DIR "" CACHE PATH "Path to ONNX Runtime C++ root (contains include/ and lib/)")

if(NOT MUJOCO_DIR OR NOT ONNXRUNTIME_DIR)
  message(FATAL_ERROR
    "Please specify -DMUJOCO_DIR=<path> and -DONNXRUNTIME_DIR=<path>.\n"
    "Example:\n"
    "  cmake -B build -DMUJOCO_DIR=$HOME/sdk/mujoco-3.15.0 -DONNXRUNTIME_DIR=$HOME/sdk/onnxruntime-linux-x64-1.20.1"
  )
endif()

add_executable(a1_sim2sim src/main.cpp)
target_include_directories(a1_sim2sim PRIVATE
  ${CMAKE_CURRENT_SOURCE_DIR}/src
  ${MUJOCO_DIR}/include
  ${ONNXRUNTIME_DIR}/include
)
target_link_directories(a1_sim2sim PRIVATE
  ${MUJOCO_DIR}/lib
  ${ONNXRUNTIME_DIR}/lib
)
target_link_libraries(a1_sim2sim PRIVATE mujoco onnxruntime)
target_compile_options(a1_sim2sim PRIVATE -O3 -Wall -Wextra)

set_target_properties(a1_sim2sim PROPERTIES
  BUILD_RPATH "${MUJOCO_DIR}/lib;${ONNXRUNTIME_DIR}/lib"
  INSTALL_RPATH "${MUJOCO_DIR}/lib;${ONNXRUNTIME_DIR}/lib"
)
