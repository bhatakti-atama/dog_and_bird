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
find_package(std_srvs REQUIRED)
find_package(geometry_msgs REQUIRED)
find_package(nav_msgs REQUIRED)
find_package(sensor_msgs REQUIRED)
find_package(grid_map_core REQUIRED)
find_package(grid_map_ros REQUIRED)
find_package(grid_map_msgs REQUIRED)
find_package(Eigen3 REQUIRED)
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

add_library(depth_to_points_component SHARED
  src/depth_to_points_node.cpp
)
target_include_directories(depth_to_points_component PUBLIC
  $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>
  $<INSTALL_INTERFACE:include>
)
ament_target_dependencies(depth_to_points_component
  rclcpp
  rclcpp_components
  sensor_msgs
)
rclcpp_components_register_node(depth_to_points_component
  PLUGIN "dog_bird_perception::DepthToPointsNode"
  EXECUTABLE depth_to_points_node
)

add_library(elevation_fusion_core SHARED
  src/elevation_fusion.cpp
)
target_include_directories(elevation_fusion_core PUBLIC
  $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>
  $<INSTALL_INTERFACE:include>
)
target_link_libraries(elevation_fusion_core PUBLIC Eigen3::Eigen)
ament_target_dependencies(elevation_fusion_core PUBLIC grid_map_core)

add_library(elevation_fusion_component SHARED
  src/elevation_fusion_node.cpp
)
target_link_libraries(elevation_fusion_component elevation_fusion_core)
ament_target_dependencies(elevation_fusion_component
  rclcpp
  rclcpp_components
  std_msgs
  std_srvs
  geometry_msgs
  sensor_msgs
  grid_map_core
  grid_map_ros
  grid_map_msgs
  tf2
  tf2_ros
)
rclcpp_components_register_node(elevation_fusion_component
  PLUGIN "dog_bird_perception::ElevationFusionNode"
  EXECUTABLE elevation_fusion_node
)

install(TARGETS
  dog_bird_perception_core
  dog_leg_odom_component
  bird_tag_pose_component
  depth_to_points_component
  elevation_fusion_core
  elevation_fusion_component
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

  ament_add_gtest(test_depth_to_points test/test_depth_to_points.cpp)
  target_link_libraries(test_depth_to_points depth_to_points_component)
  ament_target_dependencies(test_depth_to_points sensor_msgs)

  ament_add_gtest(test_elevation_fusion test/test_elevation_fusion.cpp)
  target_link_libraries(test_elevation_fusion elevation_fusion_core)
  ament_target_dependencies(test_elevation_fusion grid_map_core grid_map_ros grid_map_msgs)

  find_package(ament_cmake_pytest REQUIRED)
  ament_add_pytest_test(test_dog_pose_ekf test/test_dog_pose_ekf.py TIMEOUT 30)
endif()

ament_package()
