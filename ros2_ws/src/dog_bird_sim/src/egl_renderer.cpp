#include "dog_bird_sim/egl_renderer.hpp"

#include <EGL/egl.h>
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstring>
#include <iostream>
#include <random>

namespace dog_bird_sim {

namespace {
constexpr int kRgbW = 640;
constexpr int kRgbH = 480;
constexpr int kDepthW = 320;
constexpr int kDepthH = 240;
}  // namespace

EglRenderer::EglRenderer(const mjModel* model, double render_hz, CameraPublishCallbacks cbs)
    : model_(model), render_hz_(render_hz), cbs_(std::move(cbs)) {
  cam_bird_rgb_ = mj_name2id(model_, mjOBJ_CAMERA, "bird/gimbal_rgb");
  cam_bird_depth_ = mj_name2id(model_, mjOBJ_CAMERA, "bird/stereo_depth");
  cam_dog_rgb_ = mj_name2id(model_, mjOBJ_CAMERA, "dog/front_rgb");
  cam_dog_depth_ = mj_name2id(model_, mjOBJ_CAMERA, "dog/depth_d435i");
  shared_qpos_.resize(model_->nq, 0.0);
  rgb_scratch_.resize(kRgbW * kRgbH * 3);
  depth_scratch_.resize(kDepthW * kDepthH);
}

EglRenderer::~EglRenderer() { stop(); }

void EglRenderer::try_update_state(const mjData* src_data) {
  std::unique_lock<std::mutex> lock(state_mutex_, std::try_to_lock);
  if (!lock.owns_lock()) return;
  std::memcpy(shared_qpos_.data(), src_data->qpos, static_cast<size_t>(model_->nq) * sizeof(mjtNum));
  shared_time_ = src_data->time;
  has_state_ = true;
}

void EglRenderer::start() {
  if (running_.exchange(true)) return;
  thread_ = std::thread(&EglRenderer::render_loop, this);
}

void EglRenderer::stop() {
  running_.store(false);
  if (thread_.joinable()) thread_.join();
}

sensor_msgs::msg::CameraInfo::UniquePtr EglRenderer::make_camera_info(
    int cam_id, const std::string& frame_id, int width, int height,
    const builtin_interfaces::msg::Time& stamp) const {
  auto info = std::make_unique<sensor_msgs::msg::CameraInfo>();
  info->header.stamp = stamp;
  info->header.frame_id = frame_id;
  info->width = static_cast<uint32_t>(width);
  info->height = static_cast<uint32_t>(height);
  info->distortion_model = "plumb_bob";
  info->d = {0.0, 0.0, 0.0, 0.0, 0.0};

  const double fovy_rad = model_->cam_fovy[cam_id] * M_PI / 180.0;
  const double fy = 0.5 * static_cast<double>(height) / std::tan(0.5 * fovy_rad);
  const double fx = fy;
  const double cx = 0.5 * static_cast<double>(width);
  const double cy = 0.5 * static_cast<double>(height);
  info->k = {fx, 0.0, cx, 0.0, fy, cy, 0.0, 0.0, 1.0};
  info->r = {1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0};
  info->p = {fx, 0.0, cx, 0.0, 0.0, fy, cy, 0.0, 0.0, 0.0, 1.0, 0.0};
  return info;
}

void EglRenderer::render_camera_rgb(
    int cam_id,
    const std::string& frame_id,
    int width,
    int height,
    const builtin_interfaces::msg::Time& stamp,
    const std::function<void(sensor_msgs::msg::Image::UniquePtr, sensor_msgs::msg::CameraInfo::UniquePtr)>& pub_fn,
    mjvScene* scn,
    mjvOption* opt,
    mjrContext* con,
    mjData* rdata) {
  if (cam_id < 0 || !pub_fn) return;
  mjvCamera cam;
  mjv_defaultCamera(&cam);
  cam.type = mjCAMERA_FIXED;
  cam.fixedcamid = cam_id;

  const mjrRect viewport{0, 0, width, height};
  mjv_updateScene(model_, rdata, opt, nullptr, &cam, mjCAT_ALL, scn);
  mjr_render(viewport, scn, con);
  mjr_readPixels(rgb_scratch_.data(), nullptr, viewport, con);

  auto img = std::make_unique<sensor_msgs::msg::Image>();
  img->header.stamp = stamp;
  img->header.frame_id = frame_id;
  img->height = static_cast<uint32_t>(height);
  img->width = static_cast<uint32_t>(width);
  img->encoding = "rgb8";
  img->is_bigendian = 0;
  img->step = static_cast<uint32_t>(width * 3);
  img->data.resize(static_cast<size_t>(width) * height * 3);

  // Flip vertically from OpenGL bottom-left origin directly into ROS message buffer.
  const size_t row_bytes = static_cast<size_t>(width) * 3;
  for (int r = 0; r < height; ++r) {
    const unsigned char* src = rgb_scratch_.data() + static_cast<size_t>(height - 1 - r) * row_bytes;
    unsigned char* dst = img->data.data() + static_cast<size_t>(r) * row_bytes;
    std::memcpy(dst, src, row_bytes);
  }
  pub_fn(std::move(img), make_camera_info(cam_id, frame_id, width, height, stamp));
}

void EglRenderer::render_camera_depth(
    int cam_id,
    const std::string& frame_id,
    int width,
    int height,
    float quad_noise_coeff,
    float min_range_m,
    float max_range_m,
    const builtin_interfaces::msg::Time& stamp,
    const std::function<void(sensor_msgs::msg::Image::UniquePtr, sensor_msgs::msg::CameraInfo::UniquePtr)>& pub_fn,
    mjvScene* scn,
    mjvOption* opt,
    mjrContext* con,
    mjData* rdata) {
  if (cam_id < 0 || !pub_fn) return;
  mjvCamera cam;
  mjv_defaultCamera(&cam);
  cam.type = mjCAMERA_FIXED;
  cam.fixedcamid = cam_id;

  const mjrRect viewport{0, 0, width, height};
  mjv_updateScene(model_, rdata, opt, nullptr, &cam, mjCAT_ALL, scn);
  mjr_render(viewport, scn, con);
  mjr_readPixels(nullptr, depth_scratch_.data(), viewport, con);

  const float extent = static_cast<float>(model_->stat.extent);
  const float znear = static_cast<float>(model_->vis.map.znear) * extent;
  const float zfar = static_cast<float>(model_->vis.map.zfar) * extent;

  auto img = std::make_unique<sensor_msgs::msg::Image>();
  img->header.stamp = stamp;
  img->header.frame_id = frame_id;
  img->height = static_cast<uint32_t>(height);
  img->width = static_cast<uint32_t>(width);
  img->encoding = "32FC1";
  img->is_bigendian = 0;
  img->step = static_cast<uint32_t>(width * sizeof(float));
  img->data.resize(static_cast<size_t>(width) * height * sizeof(float));

  static thread_local std::mt19937 rng(1337);
  std::normal_distribution<float> norm(0.0f, 1.0f);

  float* out_ptr = reinterpret_cast<float*>(img->data.data());
  for (int r = 0; r < height; ++r) {
    const float* src = depth_scratch_.data() + static_cast<size_t>(height - 1 - r) * width;
    float* dst = out_ptr + static_cast<size_t>(r) * width;
    for (int c = 0; c < width; ++c) {
      const float d = src[c];
      float z = (d >= 0.9999f)
                    ? std::numeric_limits<float>::quiet_NaN()
                    : (znear / (1.0f - d * (1.0f - znear / zfar)));
      if (std::isfinite(z)) {
        if (z < min_range_m || z > max_range_m) {
          z = std::numeric_limits<float>::quiet_NaN();
        } else if (quad_noise_coeff > 0.0f) {
          // Quadratic range noise (spec 13-sensors.md): Bird stereo & Dog D435i.
          z = std::max(min_range_m, z + quad_noise_coeff * z * z * norm(rng));
        }
      }
      dst[c] = z;
    }
  }
  pub_fn(std::move(img), make_camera_info(cam_id, frame_id, width, height, stamp));
}

void EglRenderer::render_loop() {
  EGLDisplay dpy = eglGetDisplay(EGL_DEFAULT_DISPLAY);
  if (dpy == EGL_NO_DISPLAY || !eglInitialize(dpy, nullptr, nullptr)) {
    std::cerr << "[EglRenderer] Failed to initialize EGL display\n";
    return;
  }
  const EGLint cfg_attribs[] = {
      EGL_SURFACE_TYPE, EGL_PBUFFER_BIT,
      EGL_RED_SIZE, 8, EGL_GREEN_SIZE, 8, EGL_BLUE_SIZE, 8,
      EGL_DEPTH_SIZE, 24,
      EGL_RENDERABLE_TYPE, EGL_OPENGL_BIT,
      EGL_NONE};
  EGLConfig egl_cfg;
  EGLint num_cfg = 0;
  if (!eglChooseConfig(dpy, cfg_attribs, &egl_cfg, 1, &num_cfg) || num_cfg == 0) {
    std::cerr << "[EglRenderer] Failed to choose EGL config\n";
    eglTerminate(dpy);
    return;
  }
  eglBindAPI(EGL_OPENGL_API);
  const EGLint pbuf_attribs[] = {EGL_WIDTH, kRgbW, EGL_HEIGHT, kRgbH, EGL_NONE};
  EGLSurface surf = eglCreatePbufferSurface(dpy, egl_cfg, pbuf_attribs);
  EGLContext ctx = eglCreateContext(dpy, egl_cfg, EGL_NO_CONTEXT, nullptr);
  if (ctx == EGL_NO_CONTEXT || !eglMakeCurrent(dpy, surf, surf, ctx)) {
    std::cerr << "[EglRenderer] Failed to make EGL context current\n";
    eglTerminate(dpy);
    return;
  }

  mjData* rdata = mj_makeData(model_);
  mjvScene scn;
  mjvOption opt;
  mjrContext con;
  mjv_defaultScene(&scn);
  mjv_defaultOption(&opt);
  mjr_defaultContext(&con);
  mjv_makeScene(model_, &scn, 2000);
  mjr_makeContext(model_, &con, mjFONTSCALE_150);
  mjr_setBuffer(mjFB_OFFSCREEN, &con);

  const auto period = std::chrono::duration<double>(1.0 / std::max(1.0, render_hz_));
  while (running_.load()) {
    const auto t0 = std::chrono::steady_clock::now();
    double sim_t = 0.0;
    bool ready = false;
    {
      std::lock_guard<std::mutex> lock(state_mutex_);
      if (has_state_) {
        std::memcpy(rdata->qpos, shared_qpos_.data(), static_cast<size_t>(model_->nq) * sizeof(mjtNum));
        sim_t = shared_time_;
        ready = true;
      }
    }
    if (ready) {
      mj_kinematics(model_, rdata);
      mj_camlight(model_, rdata);
      builtin_interfaces::msg::Time stamp;
      stamp.sec = static_cast<int32_t>(std::floor(sim_t));
      stamp.nanosec = static_cast<uint32_t>((sim_t - stamp.sec) * 1e9);

      render_camera_rgb(cam_bird_rgb_, "bird/gimbal_rgb_optical", kRgbW, kRgbH, stamp, cbs_.bird_rgb, &scn, &opt, &con, rdata);
      render_camera_depth(cam_bird_depth_, "bird/stereo_depth_optical", kDepthW, kDepthH, 0.002f, 0.30f, 10.0f, stamp, cbs_.bird_depth, &scn, &opt, &con, rdata);
      render_camera_rgb(cam_dog_rgb_, "dog/front_rgb_optical", kRgbW, kRgbH, stamp, cbs_.dog_rgb, &scn, &opt, &con, rdata);
      render_camera_depth(cam_dog_depth_, "dog/depth_d435i_optical", kDepthW, kDepthH, 0.0015f, 0.25f, 4.0f, stamp, cbs_.dog_depth, &scn, &opt, &con, rdata);
    }

    const auto elapsed = std::chrono::steady_clock::now() - t0;
    if (elapsed < period) {
      std::this_thread::sleep_for(period - elapsed);
    }
  }

  mjr_freeContext(&con);
  mjv_freeScene(&scn);
  mj_deleteData(rdata);
  eglMakeCurrent(dpy, EGL_NO_SURFACE, EGL_NO_SURFACE, EGL_NO_CONTEXT);
  eglDestroyContext(dpy, ctx);
  eglDestroySurface(dpy, surf);
  eglTerminate(dpy);
}

}  // namespace dog_bird_sim
