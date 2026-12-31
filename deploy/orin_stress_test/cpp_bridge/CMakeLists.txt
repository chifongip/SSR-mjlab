cmake_minimum_required(VERSION 3.16)
project(ssr_ros2_bridge LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

if(NOT CMAKE_BUILD_TYPE)
  set(CMAKE_BUILD_TYPE Release CACHE STRING "Build type" FORCE)
endif()

# Always lock onto the caller's active Python (e.g. conda env ssr_stress)
set(Python3_FIND_STRATEGY LOCATION)
find_package(Python3 REQUIRED COMPONENTS Interpreter Development.Module)

find_package(rclcpp REQUIRED)
find_package(sensor_msgs REQUIRED)
find_package(aimdk_msgs REQUIRED)

# 3-tier pybind11 discovery: pip/conda pybind11 -> ROS pybind11_vendor -> /usr/include/pybind11
find_package(pybind11 CONFIG QUIET)
if(NOT pybind11_FOUND)
  find_package(pybind11_vendor QUIET)
  find_package(pybind11 CONFIG QUIET)
endif()

if(pybind11_FOUND)
  message(STATUS "Building _ssr_ros2_bridge via pybind11_add_module (${pybind11_DIR})")
  pybind11_add_module(_ssr_ros2_bridge MODULE ssr_ros2_bridge.cpp)
else()
  find_path(PYBIND11_INCLUDE_DIR pybind11/pybind11.h
    PATHS /usr/include /usr/local/include
  )
  if(NOT PYBIND11_INCLUDE_DIR)
    message(FATAL_ERROR
      "pybind11 not found. Run 'pip install pybind11' in your active Python/conda environment "
      "or install pybind11-dev.")
  endif()
  message(STATUS "Building _ssr_ros2_bridge via header-only pybind11 (${PYBIND11_INCLUDE_DIR})")
  add_library(_ssr_ros2_bridge MODULE ssr_ros2_bridge.cpp)
  target_include_directories(_ssr_ros2_bridge PRIVATE "${PYBIND11_INCLUDE_DIR}")
  target_link_libraries(_ssr_ros2_bridge PRIVATE Python3::Module)

  execute_process(
    COMMAND "${Python3_EXECUTABLE}" -c "import sysconfig; print(sysconfig.get_config_var('EXT_SUFFIX') or '.so')"
    OUTPUT_VARIABLE PY_EXT_SUFFIX
    OUTPUT_STRIP_TRAILING_WHITESPACE
  )
  set_target_properties(_ssr_ros2_bridge PROPERTIES
    PREFIX ""
    SUFFIX "${PY_EXT_SUFFIX}"
    CXX_VISIBILITY_PRESET hidden
  )
endif()

target_compile_options(_ssr_ros2_bridge PRIVATE -O3 -Wall -Wextra)

# Link rclcpp, sensor_msgs, and aimdk_msgs (supports both modern ament targets and legacy variables)
target_link_libraries(_ssr_ros2_bridge PRIVATE rclcpp::rclcpp)
if(TARGET sensor_msgs::sensor_msgs__rosidl_typesupport_cpp)
  target_link_libraries(_ssr_ros2_bridge PRIVATE sensor_msgs::sensor_msgs__rosidl_typesupport_cpp)
else()
  target_include_directories(_ssr_ros2_bridge PRIVATE ${sensor_msgs_INCLUDE_DIRS})
  target_link_libraries(_ssr_ros2_bridge PRIVATE ${sensor_msgs_LIBRARIES})
endif()

if(TARGET aimdk_msgs::aimdk_msgs__rosidl_typesupport_cpp)
  target_link_libraries(_ssr_ros2_bridge PRIVATE aimdk_msgs::aimdk_msgs__rosidl_typesupport_cpp)
else()
  target_include_directories(_ssr_ros2_bridge PRIVATE ${aimdk_msgs_INCLUDE_DIRS})
  target_link_libraries(_ssr_ros2_bridge PRIVATE ${aimdk_msgs_LIBRARIES})
endif()

# Emit the compiled extension right beside stress_test_head_policy.py
set(SSR_BRIDGE_OUTPUT_DIR "${CMAKE_CURRENT_SOURCE_DIR}/.." CACHE PATH "Output directory for _ssr_ros2_bridge.so")
set_target_properties(_ssr_ros2_bridge PROPERTIES
  LIBRARY_OUTPUT_DIRECTORY "${SSR_BRIDGE_OUTPUT_DIR}"
  BUILD_WITH_INSTALL_RPATH FALSE
  INSTALL_RPATH_USE_LINK_PATH TRUE
)
