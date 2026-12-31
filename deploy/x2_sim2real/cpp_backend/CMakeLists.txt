cmake_minimum_required(VERSION 3.16)
project(ssr_x2_real LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

if(NOT CMAKE_BUILD_TYPE)
  set(CMAKE_BUILD_TYPE Release CACHE STRING "Build type" FORCE)
endif()

# Lock onto the caller's active Python (e.g. conda env ssr_stress)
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

set(SSR_X2_SOURCES
  ssr_x2_controller.cpp
  py_binding.cpp
)

if(pybind11_FOUND)
  message(STATUS "Building _ssr_x2_real via pybind11_add_module (${pybind11_DIR})")
  pybind11_add_module(_ssr_x2_real MODULE ${SSR_X2_SOURCES})
else()
  find_path(PYBIND11_INCLUDE_DIR pybind11/pybind11.h
    PATHS /usr/include /usr/local/include
  )
  if(NOT PYBIND11_INCLUDE_DIR)
    message(FATAL_ERROR
      "pybind11 not found. Run 'pip install pybind11' in your active Python/conda environment "
      "or install pybind11-dev.")
  endif()
  message(STATUS "Building _ssr_x2_real via header-only pybind11 (${PYBIND11_INCLUDE_DIR})")
  add_library(_ssr_x2_real MODULE ${SSR_X2_SOURCES})
  target_include_directories(_ssr_x2_real PRIVATE "${PYBIND11_INCLUDE_DIR}")
  target_link_libraries(_ssr_x2_real PRIVATE Python3::Module)

  execute_process(
    COMMAND "${Python3_EXECUTABLE}" -c "import sysconfig; print(sysconfig.get_config_var('EXT_SUFFIX') or '.so')"
    OUTPUT_VARIABLE PY_EXT_SUFFIX
    OUTPUT_STRIP_TRAILING_WHITESPACE
  )
  set_target_properties(_ssr_x2_real PROPERTIES
    PREFIX ""
    SUFFIX "${PY_EXT_SUFFIX}"
    CXX_VISIBILITY_PRESET hidden
  )
endif()

target_include_directories(_ssr_x2_real PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}")
target_compile_options(_ssr_x2_real PRIVATE -O3 -Wall -Wextra)

target_link_libraries(_ssr_x2_real PRIVATE rclcpp::rclcpp)
if(TARGET sensor_msgs::sensor_msgs__rosidl_typesupport_cpp)
  target_link_libraries(_ssr_x2_real PRIVATE sensor_msgs::sensor_msgs__rosidl_typesupport_cpp)
else()
  target_include_directories(_ssr_x2_real PRIVATE ${sensor_msgs_INCLUDE_DIRS})
  target_link_libraries(_ssr_x2_real PRIVATE ${sensor_msgs_LIBRARIES})
endif()

if(TARGET aimdk_msgs::aimdk_msgs__rosidl_typesupport_cpp)
  target_link_libraries(_ssr_x2_real PRIVATE aimdk_msgs::aimdk_msgs__rosidl_typesupport_cpp)
else()
  target_include_directories(_ssr_x2_real PRIVATE ${aimdk_msgs_INCLUDE_DIRS})
  target_link_libraries(_ssr_x2_real PRIVATE ${aimdk_msgs_LIBRARIES})
endif()

set(SSR_X2_OUTPUT_DIR "${CMAKE_CURRENT_SOURCE_DIR}/.." CACHE PATH "Output directory for _ssr_x2_real.so")
set_target_properties(_ssr_x2_real PROPERTIES
  LIBRARY_OUTPUT_DIRECTORY "${SSR_X2_OUTPUT_DIR}"
  BUILD_WITH_INSTALL_RPATH FALSE
  INSTALL_RPATH_USE_LINK_PATH TRUE
)
