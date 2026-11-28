#pragma once
// The "real robot" for realism tests (docs/work-log.md Phase 35, Phase D): a separate MuJoCo
// model + data that the MPC controls but does not plan with. It can differ from the planner's
// model (mass, friction), be observed through noisy measurements, receive delayed commands and
// be pushed. With default PlantSettings it steps exactly like RobotUtils::step() on the
// planner's own data, so a plant run reproduces a plain run byte for byte.
//
// Usage per MPC step (main/humanoid_mpc.cpp):
//     Eigen::VectorXd x_meas = plant.measure();          // true state + noise
//     plant.exportIntegrationState(s); robot.setIntegrationState(s); robot.setState(x_meas);
//     mpc.stepOnce(x_meas, u);
//     plant.step(u, step, dt, substeps);                 // delay, pushes, physics

#include "ilqr/plant_settings.hpp"
#include "ilqr/robot_utils.hpp"
#include <deque>
#include <random>
#include <vector>

class Plant {
public:
    // Loads its own copy of the model and configures it like the planner's (impratio, timestep,
    // gravity), then applies the mass/friction scaling. ok() is false if loading failed.
    Plant(const PlantSettings& settings, const std::string& model_path,
          const std::string& left_foot, const std::string& right_foot,
          double physics_dt, const double gravity[3], double impratio);

    Plant(const Plant&) = delete;  // owns MuJoCo model/data through RobotUtils
    Plant& operator=(const Plant&) = delete;

    bool ok() const { return ok_; }
    int nx() const { return robot_.nx(); }

    void setState(const Eigen::VectorXd& x) { robot_.setState(x); }
    Eigen::VectorXd trueState() const;
    // True state plus Gaussian measurement noise (orientation noise as a small body-frame
    // rotation, quaternion re-normalized). Without noise: exactly trueState().
    Eigen::VectorXd measure();
    // Everything mj_step reads (qpos, qvel, act, ctrl, warm start, applied forces, ...), to seed
    // the planner's live data like a plain run would have it.
    void exportIntegrationState(std::vector<mjtNum>& state) const;

    // Applies the command from control_delay_steps MPC steps ago (the first command fills the
    // pipeline), sets the push forces active at t = step * mpc_dt, and runs `substeps` physics
    // steps.
    void step(const Eigen::VectorXd& u_cmd, int step, double mpc_dt, int substeps);

    double totalMass() const;
    const Eigen::VectorXd& lastAppliedControl() const { return u_applied_; }
    mjModel* model() const { return robot_.model(); }
    mjData* data() const { return robot_.data(); }

private:
    PlantSettings s_;
    RobotUtils robot_;
    bool ok_ = false;
    std::deque<Eigen::VectorXd> pipeline_;
    std::vector<int> push_body_;
    std::mt19937 rng_;
    Eigen::VectorXd u_applied_;
};
