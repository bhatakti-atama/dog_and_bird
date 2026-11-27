# Sensors: matching the real robots

Part of the [Bird-Guided Blind Jump design](README.md).

Each simulated sensor is modelled on what the real robot carries, so the claim "this is what a Go2 and an X2 could see" holds. This was checked against Unitree's official Go2 spec table (supplied by the user), vendor pages, and retailer specs on 2026-11-27. Where sources disagree, or where we deviate from the real robot, it says so.

## Dog: Unitree Go2 (EDU)

| Sensor | Real robot | How we simulate it |
| --- | --- | --- |
| **4D LiDAR (Unitree L1)** | Field of view 360° × 90°, minimum range 0.05 m, maximum range 20–30 m. About **21,600 effective points/s**, 11 Hz rotation and 180 Hz vertical scan. Accuracy about ±2 cm, with a built-in IMU | MuJoCo ray casting with the same field of view, range, point rate, and ±2 cm noise. The scan pattern is non-repeating, so it is **sparse per frame**, about 2,000 points per rotation. This is the Dog's main near-edge sensor |
| **Front camera** | HD wide-angle, 1280 × 720, 120° field of view, RGB only | Rendered RGB. Used for the Dog's side of the side-by-side video, not for mapping |
| **Depth camera** | **Standard on the EDU** (Unitree's official spec table: depth camera ● for EDU only). Retailers name an Intel RealSense D435i | Modelled as a D435i, starting from MuJoCo Menagerie's `realsense_d435i` model: depth field of view about 86° × 57°, minimum range about 0.2–0.3 m, with error that grows with distance |
| **IMU and joint encoders** | Standard | Provided by Unitree's model (see below). Proprioception for the policy and for the Dog's leg/IMU odometry |
| **GPS (4G module)** | On PRO, X, and EDU | Not used by the Dog. The Bird tracks it with centimetre accuracy instead, which the jump needs |
| **Foot-end force sensors** | Standard on the EDU only (official spec table) | Available as contact sensing for the policy and for detecting touchdown |

**Consequences for the design**
- **The near edge comes mainly from the LiDAR.** Its 0.05 m minimum range covers the ground right at the feet, which the depth camera's 0.2–0.3 m minimum can't see.
- **The LiDAR is sparse per frame,** so the Dog accumulates scans while it stands at the take-off pose, about 1–2 s, before the map is frozen. Freezing waits for enough near-edge points (see [Perception, fusion, and planning](07-perception-fusion-planning.md)).
- **The L1's exact mounting pose on the Go2 isn't confirmed by public specs.** Take it from Unitree's official Go2 robot description (its URDF), not from guesswork. The visibility rule depends on it.
- **Which Go2:** we emulate the **Go2 EDU**. It is the version with the depth camera, foot force sensors, and secondary development (custom code) support, per Unitree's official spec table.
- **The design must not depend on the EDU-only extras.** The near edge comes mainly from the LiDAR, the depth camera adds to it, and the policy must work without the foot force sensors. The claim is: *built for the Go2 EDU, and should also work on the Go2 X* (which can run custom code, but has only the LiDAR and RGB camera). AIR and PRO can't run custom code, so they are out.
- **LiDAR-only ablation (required):** run the evaluation with the depth camera off and no foot force input, to back up the Go2 X claim.

## Bird: Skydio X2

| Sensor | Real robot | How we simulate it |
| --- | --- | --- |
| **Navigation cameras** | Six 4K fisheye navigation cameras (200°), giving 360° stereo vision for obstacle avoidance. **No dedicated depth sensor**: depth comes from stereo | A rendered **depth image standing in for stereo depth**, with stereo-like noise: error grows roughly with the square of distance. Accurate at 1–2 m companion height, much noisier at survey altitude, which suits the coarse survey map |
| **Gimbal camera** | 4K60 HDR colour camera, tilting −110° to +45° (to +90° with an accessory), so it can look straight down. Some variants add a FLIR thermal imager | Rendered RGB on a tilting gimbal. Used for **AprilTag detection** on the Dog's back, and for the Bird's video view. No thermal |
| **GPS, barometer, compass, IMU** | Standard. With visual navigation, these give its pose estimate | The Bird's pose is ground truth plus simulated drift noise (see [Bird flight](08-bird-flight.md)). The onboard GPS is also what makes a GPS-style target coordinate realistic |
| **Weight** | About 1.33 kg with battery | **Matches.** The Menagerie model is 1.325 kg: four 0.25 kg rotor arms plus a 0.325 kg body. It has four thrust motors of 0–13 N each, and only a third-person tracking camera, so all the sensors above are added |

**Consequences for the design**
- "Angled RGB-D camera" in other documents means this pair: the gimbal RGB camera for tags and video, and stereo-style depth from the navigation cameras for heights.
- **Stereo error growing with distance** gives an honest reason why the survey map is coarse and the close-up scout is needed. It should be modelled, not replaced with a flat noise level.

## Simulation assets: what exists, and what we add

Checked 2026-11-27 by reading the model files.

| Asset | Sensors it ships with | What we add |
| --- | --- | --- |
| Go2: MuJoCo Menagerie `unitree_go2` | An IMU *site* only. No sensors defined | Not used. Unitree's own model below matches the official actuator config |
| **Go2: Unitree `unitree_mujoco` / `unitree_rl_mjlab`** (chosen) | **IMU** (gyro, accelerometer, velocimeter) and **per-joint position, velocity, and torque** sensors, with noise on some | The L1 LiDAR, the front camera, the depth camera, and the foot force sensors |
| Skydio X2: Menagerie `skydio_x2` (chosen) | IMU (gyro, accelerometer, orientation) and a third-person tracking camera | The gimbal RGB camera and the stereo-style depth camera (a few lines of MJCF each, rendered by MuJoCo) |
| Crazyflie 2: Menagerie `bitcraze_crazyflie_2` | Same IMU set | Not used. At 27 g it is too small for this job |
| RealSense D435i: Menagerie `realsense_d435i` | Geometry only. It's a mount model, with no rendering setup | Starting point for the Dog's depth camera mount |

**Tools that fill the gaps**
- **[MuJoCo-LiDAR](https://github.com/TATP-233/MuJoCo-LiDAR)** (`mujoco-lidar`): fast LiDAR ray casting for MuJoCo with CPU, JAX, and Warp backends, ROS 2 examples, and a ready **Unitree Go2 example**. It ships Velodyne, Livox, and Ouster patterns, and supports **custom patterns**. There's no Unitree L1 preset, so we define the L1's pattern ourselves (360° × 90°, about 21,600 points/s). The JAX and Warp backends could also serve ray casting during training. This is a strong candidate for the Dog's LiDAR.
- **No ready-made MuJoCo drone with a full sensor set fits this project.** MuJoCo-Drones-Gym (arXiv 2606.08039) offers RGB, depth, and segmentation cameras on drones, but it is a training environment rather than a model to drop into our scene. Adding cameras to the X2 model is simpler.

## Sources

- [Unitree Go2 official page](https://www.unitree.com/go2/)
- [Unitree L1 LiDAR page](https://unitree.com/LiDAR)
- [Unitree L1 retailer specs (RobotShop)](https://ca.robotshop.com/products/unitree-4d-lidar-l1-pm-omnidirectional-ultra-wide-angle-bionic-laser-radar)
- [Go2 EDU sensors (RoboStore)](https://robostore.com/blogs/news/go2-edu-robot-advanced-sensors-4d-lidar-and-ai-computing-power-for-true-autonomy)
- [Go2 foot-end force sensors (Unitree)](https://unitree.com/go2/foot)
- [Go2 EDU Plus listing (Scan)](https://www.scan.co.uk/products/unitree-go2-edu-plus-quadruped-robot-hd-wide-angle-camera-wifi-6-4g-module-intelligent-detection-and)
- [Skydio X2D datasheet](https://pages.skydio.com/rs/784-TUF-591/images/skydio-x2d-datasheet-x2-pg.pdf)
- [Skydio X2 reseller specs (MFE)](https://mfe-is.com/product/skydio-x2/)
- [MuJoCo-LiDAR](https://github.com/TATP-233/MuJoCo-LiDAR)
- [MuJoCo-Drones-Gym (arXiv 2606.08039)](https://arxiv.org/abs/2606.08039)
- [unitree_mujoco](https://github.com/unitreerobotics/unitree_mujoco)
- [unitree_rl_mjlab](https://github.com/unitreerobotics/unitree_rl_mjlab)
