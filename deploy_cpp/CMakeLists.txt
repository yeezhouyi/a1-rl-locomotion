cmake_minimum_required(VERSION 3.16)
project(a1_v2_sim2sim LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

option(BUILD_TESTING "Build standalone C++ unit tests" ON)

if(BUILD_TESTING)
  enable_testing()
  add_executable(test_policy_config tests/test_policy_config.cpp)
  target_include_directories(test_policy_config PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/src)
  if(MSVC)
    target_compile_options(test_policy_config PRIVATE /W4)
  else()
    target_compile_options(test_policy_config PRIVATE -O2 -Wall -Wextra)
  endif()
  add_test(NAME test_policy_config COMMAND test_policy_config)
endif()

# Pass -DMUJOCO_DIR=... -DONNXRUNTIME_DIR=... or set MUJOCO_DIR / ONNXRUNTIME_DIR env vars
set(MUJOCO_DIR "$ENV{MUJOCO_DIR}" CACHE PATH "Path to MuJoCo C SDK root (contains include/ and lib/)")
set(ONNXRUNTIME_DIR "$ENV{ONNXRUNTIME_DIR}" CACHE PATH "Path to ONNX Runtime C++ root (contains include/ and lib/)")

if(MUJOCO_DIR AND ONNXRUNTIME_DIR)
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
  if(MSVC)
    target_compile_options(a1_sim2sim PRIVATE /O2 /W4)
  else()
    target_compile_options(a1_sim2sim PRIVATE -O3 -Wall -Wextra)
  endif()

  set_target_properties(a1_sim2sim PROPERTIES
    BUILD_RPATH "${MUJOCO_DIR}/lib;${ONNXRUNTIME_DIR}/lib"
    INSTALL_RPATH "${MUJOCO_DIR}/lib;${ONNXRUNTIME_DIR}/lib"
  )
else()
  message(STATUS
    "MUJOCO_DIR or ONNXRUNTIME_DIR not set; skipping a1_sim2sim target (unit tests still built).\n"
    "Pass -DMUJOCO_DIR=<path> -DONNXRUNTIME_DIR=<path> to build a1_sim2sim."
  )
endif()
