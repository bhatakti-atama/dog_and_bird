// Plan 11 Task 3: Verify all 3 Stage 9 continuous 4 cm <hfield> biome scenes load & step in C++ MuJoCo.

#include <cmath>
#include <filesystem>
#include <string>
#include <vector>

#include <gtest/gtest.h>
#include <mujoco/mujoco.h>

namespace fs = std::filesystem;

TEST(Stage9HfieldSceneLoad, test_all_stage9_biome_scenes_load_and_step) {
  const fs::path repo_root(DOGBIRD_REPO_ROOT);
  const fs::path scenes_dir = repo_root / "ros2_ws" / "src" / "dog_bird_sim" / "scenes";
  const std::vector<std::string> scene_files = {
      "stage9_desert_hfield.xml",
      "stage9_alpine_scree.xml",
      "stage9_urban_rubble.xml",
      "stage10_m2_showcase_canyon.xml",
  };

  for (const auto & fname : scene_files) {
    const fs::path xml_path = scenes_dir / fname;
    ASSERT_TRUE(fs::is_regular_file(xml_path)) << "Missing Stage 9 biome scene: " << xml_path;

    char err[1024] = {0};
    mjModel * m = mj_loadXML(xml_path.c_str(), nullptr, err, sizeof(err));
    ASSERT_NE(m, nullptr) << "Failed to load " << fname << ": " << err;
    EXPECT_EQ(m->nhfield, 1) << fname << " should contain exactly 1 continuous <hfield>";
    EXPECT_GE(m->hfield_nrow[0], 100) << fname << " <hfield> nrow too small";
    EXPECT_GE(m->hfield_ncol[0], 200) << fname << " <hfield> ncol too small";

    mjData * d = mj_makeData(m);
    ASSERT_NE(d, nullptr);

    // Place Dog on upper continuous plateau and Bird above, then step 100 physics ticks (0.5 s).
    const int dog_jnt = mj_name2id(m, mjOBJ_JOINT, "dog/");
    if (dog_jnt >= 0) {
      const int adr = m->jnt_qposadr[dog_jnt];
      d->qpos[adr + 0] = 1.5;
      d->qpos[adr + 1] = 0.0;
      d->qpos[adr + 2] = 0.35;
    }
    mj_forward(m, d);
    for (int i = 0; i < 100; ++i) {
      mj_step(m, d);
    }
    for (int i = 0; i < m->nq; ++i) {
      ASSERT_TRUE(std::isfinite(d->qpos[i])) << fname << " produced non-finite qpos[" << i << "]";
    }

    mj_deleteData(d);
    mj_deleteModel(m);
  }
}
