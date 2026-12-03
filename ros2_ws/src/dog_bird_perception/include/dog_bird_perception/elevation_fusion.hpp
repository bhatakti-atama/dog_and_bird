#pragma once

#include <cstdint>
#include <string>

#include <Eigen/Geometry>
#include <grid_map_core/GridMap.hpp>

namespace dog_bird_perception {

enum class PointSource : uint8_t {
  kDog = 1,
  kBird = 2,
};

struct FusionConfig {
  std::string map_frame{"map"};
  double resolution{0.05};
  double length_x{10.0};
  double length_y{6.0};
  double center_x{4.5};
  double center_y{2.0};
  double min_variance_m2{1e-4};
  double max_point_z_m{1.5};
  double min_point_z_m{-2.5};
  double dog_box_half_x{0.45};
  double dog_box_half_y{0.28};
  double dog_box_min_z{-0.22};
  double dog_box_max_z{0.35};
  double cliff_jump_threshold_m{0.45};
};

class ElevationFusionGrid {
 public:
  explicit ElevationFusionGrid(const FusionConfig& cfg = FusionConfig{});

  void reset();
  void recenter(double center_x, double center_y);

  bool is_inside_dog_box(const Eigen::Vector3d& p_map, const Eigen::Isometry3d& T_dog_map) const;

  bool integrate_point(
      const Eigen::Vector3d& p_map,
      double variance_m2,
      PointSource src,
      const Eigen::Isometry3d* T_dog_map = nullptr);

  const grid_map::GridMap& fused_map() const { return fused_map_; }
  const grid_map::GridMap& dog_map() const { return dog_map_; }
  const grid_map::GridMap& bird_map() const { return bird_map_; }
  const FusionConfig& config() const { return cfg_; }

 private:
  void update_cell(grid_map::GridMap& map, const grid_map::Index& idx, float z, float var) const;

  FusionConfig cfg_;
  grid_map::GridMap fused_map_;
  grid_map::GridMap dog_map_;
  grid_map::GridMap bird_map_;
};

}  // namespace dog_bird_perception
