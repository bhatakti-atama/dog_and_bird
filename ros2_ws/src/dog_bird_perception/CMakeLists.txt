cmake_minimum_required(VERSION 3.16)
project(dog_bird_perception)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

if(CMAKE_COMPILER_IS_GNUCXX OR CMAKE_CXX_COMPILER_ID MATCHES "Clang")
  add_compile_options(-Wall -Wextra -Wpedantic)
endif()

find_package(ament_cmake REQUIRED)
find_package(rclcpp REQUIRED)
find_package(rclcpp_components REQUIRED)
find_package(std_msgs REQUIRED)
find_package(geometry_msgs REQUIRED)
find_package(nav_msgs REQUIRED)
find_package(sensor_msgs REQUIRED)
find_package(tf2 REQUIRED)
find_package(tf2_ros REQUIRED)
find_package(tf2_geometry_msgs REQUIRED)
find_package(apriltag_msgs REQUIRED)

add_library(dog_bird_perception_core SHARED
  src/go2_kinematics.cpp
)
target_include_directories(dog_bird_perception_core PUBLIC
  $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>
  $<INSTALL_INTERFACE:include>
)

add_library(dog_leg_odom_component SHARED
  src/dog_leg_odom_node.cpp
)
target_link_libraries(dog_leg_odom_component dog_bird_perception_core)
ament_target_dependencies(dog_leg_odom_component
  rclcpp
  rclcpp_components
  geometry_msgs
  nav_msgs
  sensor_msgs
  tf2
  tf2_ros
)
rclcpp_components_register_node(dog_leg_odom_component
  PLUGIN "dog_bird_perception::DogLegOdomNode"
  EXECUTABLE dog_leg_odom_node
)

add_library(bird_tag_pose_component SHARED
  src/bird_tag_pose_node.cpp
)
target_link_libraries(bird_tag_pose_component dog_bird_perception_core)
ament_target_dependencies(bird_tag_pose_component
  rclcpp
  rclcpp_components
  std_msgs
  geometry_msgs
  tf2
  tf2_ros
  tf2_geometry_msgs
  apriltag_msgs
)
rclcpp_components_register_node(bird_tag_pose_component
  PLUGIN "dog_bird_perception::BirdTagPoseNode"
  EXECUTABLE bird_tag_pose_node
)

install(TARGETS
  dog_bird_perception_core
  dog_leg_odom_component
  bird_tag_pose_component
  ARCHIVE DESTINATION lib
  LIBRARY DESTINATION lib
  RUNTIME DESTINATION bin
)
install(DIRECTORY include/ DESTINATION include)

if(BUILD_TESTING)
  find_package(ament_cmake_gtest REQUIRED)

  ament_add_gtest(test_go2_kinematics test/test_go2_kinematics.cpp)
  target_link_libraries(test_go2_kinematics dog_bird_perception_core)

  ament_add_gtest(test_bird_tag_pose test/test_bird_tag_pose.cpp)
  target_link_libraries(test_bird_tag_pose bird_tag_pose_component)
  ament_target_dependencies(test_bird_tag_pose tf2 geometry_msgs tf2_geometry_msgs)

  find_package(ament_cmake_pytest REQUIRED)
  ament_add_pytest_test(test_dog_pose_ekf test/test_dog_pose_ekf.py TIMEOUT 30)
endif()

ament_package()
