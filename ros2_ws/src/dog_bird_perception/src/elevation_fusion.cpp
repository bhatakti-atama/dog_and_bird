#include "dog_bird_perception/elevation_fusion.hpp"

#include <algorithm>
#include <cmath>

namespace dog_bird_perception {

ElevationFusionGrid::ElevationFusionGrid(const FusionConfig& cfg)
    : cfg_(cfg),
      fused_map_({"elevation", "variance", "source"}),
      dog_map_({"elevation", "variance"}),
      bird_map_({"elevation", "variance"}) {
  cfg_.min_variance_m2 = std::max(1e-9, cfg_.min_variance_m2);
  const grid_map::Length length(cfg_.length_x, cfg_.length_y);
  const grid_map::Position center(cfg_.center_x, cfg_.center_y);

  auto init_map = [&](grid_map::GridMap& m) {
    m.setFrameId(cfg_.map_frame);
    m.setGeometry(length, cfg_.resolution, center);
    m.setBasicLayers({"elevation"});
    m.clearAll();
  };
  init_map(fused_map_);
  init_map(dog_map_);
  init_map(bird_map_);
}

void ElevationFusionGrid::reset() {
  fused_map_.clearAll();
  dog_map_.clearAll();
  bird_map_.clearAll();
}

void ElevationFusionGrid::recenter(double center_x, double center_y) {
  if (!std::isfinite(center_x) || !std::isfinite(center_y)) {
    return;
  }
  cfg_.center_x = center_x;
  cfg_.center_y = center_y;
  const grid_map::Length length(cfg_.length_x, cfg_.length_y);
  const grid_map::Position center(cfg_.center_x, cfg_.center_y);
  auto reinit = [&](grid_map::GridMap& m) {
    m.setGeometry(length, cfg_.resolution, center);
    m.clearAll();
  };
  reinit(fused_map_);
  reinit(dog_map_);
  reinit(bird_map_);
}

bool ElevationFusionGrid::is_inside_dog_box(
    const Eigen::Vector3d& p_map, const Eigen::Isometry3d& T_dog_map) const {
  const Eigen::Vector3d p_dog = T_dog_map * p_map;
  return std::abs(p_dog.x()) < cfg_.dog_box_half_x &&
         std::abs(p_dog.y()) < cfg_.dog_box_half_y &&
         p_dog.z() > cfg_.dog_box_min_z &&
         p_dog.z() < cfg_.dog_box_max_z;
}

void ElevationFusionGrid::update_cell(
    grid_map::GridMap& map, const grid_map::Index& idx, float z, float var) const {
  float& elev_ref = map.at("elevation", idx);
  float& var_ref = map.at("variance", idx);
  const float min_var = static_cast<float>(cfg_.min_variance_m2);
  const float v_meas = std::max(min_var, var);

  if (!std::isfinite(elev_ref) || !std::isfinite(var_ref) || var_ref <= 0.0f) {
    elev_ref = z;
    var_ref = v_meas;
    return;
  }

  // Cliff-aware outlier gate (anti-dilation):
  // Once a lower pit/cliff cell has strong multi-observation support (var_ref < 0.25 * v_meas),
  // reject stray higher edge-spill returns (z > elev_ref + thresh) so cliffs never dilate into thin air.
  if (cfg_.cliff_jump_threshold_m > 0.0) {
    const float thresh = static_cast<float>(cfg_.cliff_jump_threshold_m);
    if (z > elev_ref + thresh && var_ref < 0.25f * v_meas) {
      return;
    }
  }

  const float w_old = 1.0f / std::max(min_var, var_ref);
  const float w_new = 1.0f / v_meas;
  const float w_sum = w_old + w_new;
  if (!std::isfinite(w_sum) || w_sum <= 0.0f) {
    return;
  }
  elev_ref = (w_old * elev_ref + w_new * z) / w_sum;
  var_ref = std::max(min_var, 1.0f / w_sum);
}

bool ElevationFusionGrid::integrate_point(
    const Eigen::Vector3d& p_map,
    double variance_m2,
    PointSource src,
    const Eigen::Isometry3d* T_dog_map) {
  if (!p_map.allFinite() || !std::isfinite(variance_m2) || variance_m2 <= 0.0) {
    return false;
  }
  if (p_map.z() < cfg_.min_point_z_m || p_map.z() > cfg_.max_point_z_m) {
    return false;
  }
  if (T_dog_map != nullptr && is_inside_dog_box(p_map, *T_dog_map)) {
    return false;
  }

  grid_map::Index idx;
  if (!fused_map_.getIndex(grid_map::Position(p_map.x(), p_map.y()), idx)) {
    return false;
  }

  const float z = static_cast<float>(p_map.z());
  const float var = static_cast<float>(variance_m2);
  update_cell(fused_map_, idx, z, var);
  if (src == PointSource::kDog) {
    update_cell(dog_map_, idx, z, var);
  } else {
    update_cell(bird_map_, idx, z, var);
  }

  const bool has_dog = std::isfinite(dog_map_.at("elevation", idx));
  const bool has_bird = std::isfinite(bird_map_.at("elevation", idx));
  fused_map_.at("source", idx) = (has_dog && has_bird) ? 3.0f : (has_dog ? 1.0f : 2.0f);
  return true;
}

}  // namespace dog_bird_perception
