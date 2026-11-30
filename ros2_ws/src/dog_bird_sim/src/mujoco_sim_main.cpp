#include <memory>
#include <rclcpp/rclcpp.hpp>

#include "dog_bird_sim/mujoco_sim_node.hpp"

int main(int argc, char** argv) {
  rclcpp::init(argc, argv);
  auto node = std::make_shared<dog_bird_sim::MujocoSimNode>();
  rclcpp::spin(node);
  rclcpp::shutdown();
  return 0;
}
