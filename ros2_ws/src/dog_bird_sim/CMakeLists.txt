cmake_minimum_required(VERSION 3.16)
project(dog_bird_sim)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

if(CMAKE_COMPILER_IS_GNUCXX OR CMAKE_CXX_COMPILER_ID MATCHES "Clang")
  add_compile_options(-Wall -Wextra -Wpedantic)
endif()

find_package(ament_cmake REQUIRED)
find_package(rclcpp REQUIRED)
find_package(rclcpp_components REQUIRED)
find_package(std_msgs REQUIRED)
find_package(std_srvs REQUIRED)
find_package(geometry_msgs REQUIRED)
find_package(nav_msgs REQUIRED)
find_package(sensor_msgs REQUIRED)
find_package(rosgraph_msgs REQUIRED)
find_package(grid_map_msgs REQUIRED)
find_package(tf2_ros REQUIRED)
find_package(yaml_cpp_vendor REQUIRED)
find_package(yaml-cpp REQUIRED)
find_package(dog_bird_interfaces REQUIRED)
find_package(OpenGL REQUIRED COMPONENTS OpenGL EGL)

# Resolve pinned MuJoCo 3.11.0 and ONNX Runtime C++ SDKs from $DOGBIRD_DATA/deps (or ~/dogbird_data/deps).
if(DEFINED ENV{DOGBIRD_DATA} AND NOT "$ENV{DOGBIRD_DATA}" STREQUAL "")
  set(DOGBIRD_DEPS_DIR "$ENV{DOGBIRD_DATA}/deps")
else()
  set(DOGBIRD_DEPS_DIR "$ENV{HOME}/dogbird_data/deps")
endif()

set(MUJOCO_ROOT "${DOGBIRD_DEPS_DIR}/mujoco" CACHE PATH "MuJoCo 3.11.0 SDK root")
set(ONNXRUNTIME_ROOT "${DOGBIRD_DEPS_DIR}/onnxruntime" CACHE PATH "ONNX Runtime C++ SDK root")

find_path(MUJOCO_INCLUDE_DIR mujoco/mujoco.h PATHS "${MUJOCO_ROOT}/include" NO_DEFAULT_PATH REQUIRED)
find_library(MUJOCO_LIB mujoco PATHS "${MUJOCO_ROOT}/lib" NO_DEFAULT_PATH REQUIRED)

find_path(ORT_INCLUDE_DIR onnxruntime_cxx_api.h PATHS "${ONNXRUNTIME_ROOT}/include" NO_DEFAULT_PATH REQUIRED)
find_library(ORT_LIB NAMES onnxruntime libonnxruntime.so.1 libonnxruntime.so.1.22.0 PATHS "${ONNXRUNTIME_ROOT}/lib" NO_DEFAULT_PATH REQUIRED)

# Core physics + policy + Bird PID library (pure C++ / MuJoCo / ORT + grid_map_msgs).
add_library(dog_bird_sim_core SHARED
  src/robot_config.cpp
  src/bird_controller.cpp
  src/policy_runner.cpp
  src/lidar_l1.cpp
)
target_include_directories(dog_bird_sim_core PUBLIC
  $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>
  $<INSTALL_INTERFACE:include>
  ${MUJOCO_INCLUDE_DIR}
  ${ORT_INCLUDE_DIR}
)
target_link_libraries(dog_bird_sim_core
  ${MUJOCO_LIB}
  ${ORT_LIB}
  yaml-cpp::yaml-cpp
)
ament_target_dependencies(dog_bird_sim_core
  grid_map_msgs
  geometry_msgs
  sensor_msgs
)
set_target_properties(dog_bird_sim_core PROPERTIES
  BUILD_RPATH "${MUJOCO_ROOT}/lib;${ONNXRUNTIME_ROOT}/lib"
  INSTALL_RPATH "${MUJOCO_ROOT}/lib;${ONNXRUNTIME_ROOT}/lib"
)

# ROS 2 component library + standalone executable.
add_library(dog_bird_sim_component SHARED
  src/egl_renderer.cpp
  src/mujoco_sim_node.cpp
)
target_link_libraries(dog_bird_sim_component
  dog_bird_sim_core
  OpenGL::OpenGL
  OpenGL::EGL
)
ament_target_dependencies(dog_bird_sim_component
  rclcpp
  rclcpp_components
  std_msgs
  std_srvs
  geometry_msgs
  nav_msgs
  sensor_msgs
  rosgraph_msgs
  grid_map_msgs
  tf2_ros
  dog_bird_interfaces
)
rclcpp_components_register_nodes(dog_bird_sim_component "dog_bird_sim::MujocoSimNode")
set_target_properties(dog_bird_sim_component PROPERTIES
  BUILD_RPATH "${MUJOCO_ROOT}/lib;${ONNXRUNTIME_ROOT}/lib"
  INSTALL_RPATH "${MUJOCO_ROOT}/lib;${ONNXRUNTIME_ROOT}/lib"
)

add_executable(mujoco_sim_node src/mujoco_sim_main.cpp)
target_link_libraries(mujoco_sim_node dog_bird_sim_component)
set_target_properties(mujoco_sim_node PROPERTIES
  BUILD_RPATH "${MUJOCO_ROOT}/lib;${ONNXRUNTIME_ROOT}/lib"
  INSTALL_RPATH "${MUJOCO_ROOT}/lib;${ONNXRUNTIME_ROOT}/lib"
)

install(TARGETS dog_bird_sim_core dog_bird_sim_component
  ARCHIVE DESTINATION lib
  LIBRARY DESTINATION lib
  RUNTIME DESTINATION bin
)
install(TARGETS mujoco_sim_node DESTINATION lib/${PROJECT_NAME})
install(DIRECTORY include/ DESTINATION include)
install(DIRECTORY scenes assets DESTINATION share/${PROJECT_NAME})

if(BUILD_TESTING)
  find_package(ament_cmake_gtest REQUIRED)
  get_filename_component(DOGBIRD_REPO_ROOT "${CMAKE_CURRENT_SOURCE_DIR}/../../.." ABSOLUTE)

  ament_add_gtest(test_dc_motor test/test_dc_motor.cpp)
  target_link_libraries(test_dc_motor dog_bird_sim_core)

  ament_add_gtest(test_robot_config test/test_robot_config.cpp)
  target_link_libraries(test_robot_config dog_bird_sim_core)

  ament_add_gtest(test_sensor_tf_and_lidar test/test_sensor_tf_and_lidar.cpp)
  target_link_libraries(test_sensor_tf_and_lidar dog_bird_sim_core)
  target_compile_definitions(test_sensor_tf_and_lidar PRIVATE DOGBIRD_REPO_ROOT="${DOGBIRD_REPO_ROOT}")
  target_compile_definitions(test_robot_config PRIVATE DOGBIRD_REPO_ROOT="${DOGBIRD_REPO_ROOT}")

  ament_add_gtest(test_bird_controller test/test_bird_controller.cpp)
  target_link_libraries(test_bird_controller dog_bird_sim_core)
  target_compile_definitions(test_bird_controller PRIVATE DOGBIRD_REPO_ROOT="${DOGBIRD_REPO_ROOT}")

  ament_add_gtest(test_cpp_vs_python_parity test/test_cpp_vs_python_parity.cpp)
  target_link_libraries(test_cpp_vs_python_parity dog_bird_sim_core)
  target_compile_definitions(test_cpp_vs_python_parity PRIVATE DOGBIRD_REPO_ROOT="${DOGBIRD_REPO_ROOT}")

  ament_add_gtest(test_policy_runner_recovery test/test_policy_runner_recovery.cpp)
  target_link_libraries(test_policy_runner_recovery dog_bird_sim_core)

  ament_add_gtest(test_policy_runner_gru test/test_policy_runner_gru.cpp)
  target_link_libraries(test_policy_runner_gru dog_bird_sim_core)
  target_compile_definitions(test_policy_runner_gru PRIVATE DOGBIRD_REPO_ROOT="${DOGBIRD_REPO_ROOT}")

  ament_add_gtest(test_hfield_scene_load test/test_hfield_scene_load.cpp)
  target_link_libraries(test_hfield_scene_load dog_bird_sim_core)
  target_compile_definitions(test_hfield_scene_load PRIVATE DOGBIRD_REPO_ROOT="${DOGBIRD_REPO_ROOT}")

  ament_add_gtest(test_sim2real_perturb test/test_sim2real_perturb.cpp)
  target_link_libraries(test_sim2real_perturb dog_bird_sim_core)
endif()

ament_package()
