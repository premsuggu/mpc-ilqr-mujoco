// Integration test for MPC::stepOnce (RobotUtils + iLQR + symDerivatives + MPC + YAML config).
//
// Checks the reference-clock bookkeeping: MPC::t_idx_ (which indexes the reference window and,
// via iLQR::setGlobalTimeOffset, the contact schedule) must advance by exactly one per call
// whether the solve succeeds or fails -- the simulation advances one physics step either way.
// Before docs/work-log.md Phase 30 it only advanced on success, so every failed step
// permanently shifted the reference one step behind sim time.
//
// Failure is forced by measuring a NaN state (non-finite cost -> solve() reports failure).
// Run from the repo root.

#include "ilqr/config.hpp"
#include "ilqr/mpc.hpp"
#include "ilqr/robot_utils.hpp"
#include <cmath>
#include <iostream>
#include <limits>

namespace {

int g_failures = 0;

void expectTrue(bool cond, const std::string& msg) {
    std::cout << (cond ? "[PASS] " : "[FAIL] ") << msg << std::endl;
    if (!cond) ++g_failures;
}

}  // namespace

int main() {
    Config cfg = loadConfigFromFile("config_h1.yaml");

    RobotUtils robot;
    if (!robot.loadModel(cfg.model_path, cfg.left_foot_body_name, cfg.right_foot_body_name)) {
        std::cerr << "Failed to load model (run from the repo root)" << std::endl;
        return 1;
    }
    robot.setTimeStep(cfg.mpc.physics_dt);
    robot.setGravity(cfg.mpc.gravity[0], cfg.mpc.gravity[1], cfg.mpc.gravity[2]);
    cfg.buildCostMatrices(robot.nx(), robot.nu(), robot.nq());
    robot.setCostWeights(cfg.Q, cfg.R, cfg.Qf);
    robot.setHeightWeight(cfg.mpc.costs.W_height);
    robot.setVelocityWeight(cfg.mpc.costs.W_vel);
    robot.setUprightWeight(cfg.mpc.costs.W_upright);
    robot.setBalanceWeight(cfg.mpc.costs.w_balance);
    robot.setPelvisFeetWeight(cfg.mpc.costs.W_pelvis_feet);
    robot.setWalkWeight(cfg.mpc.costs.W_walk);
    robot.setSpeedGoal(cfg.mpc.costs.speed_goal);
    robot.setJointVelWeight(cfg.mpc.costs.W_joint_vel);
    robot.setLeftFootBodyName(cfg.left_foot_body_name);
    robot.setRightFootBodyName(cfg.right_foot_body_name);
    robot.setPelvisBodyName(cfg.pelvis_body_name);
    robot.setTorsoBodyName(cfg.torso_body_name);
    robot.setWaistLowerBodyName(cfg.waist_lower_body_name);
    if (!robot.loadReferences(cfg.q_ref_path, cfg.v_ref_path)) return 1;
    robot.setState(robot.x_ref_full_[0]);
    robot.loadContactSchedule(cfg.contact_schedule_path);

    const int N = 5;  // short horizon keeps the test fast; bookkeeping doesn't depend on N
    MPC mpc(robot, N, cfg.mpc.dt, cfg.urdf_path);
    mpc.configureNorms(cfg.norm_params);
    mpc.setBalanceTimeConstant(cfg.mpc.costs.balance_time_constant);

    Eigen::VectorXd x(robot.nx()), u(robot.nu());

    // 1) A normal step succeeds and advances the clock by one.
    robot.getState(x);
    bool ok = mpc.stepOnce(x, u);
    expectTrue(ok, "stepOnce succeeds from the standing reference");
    expectTrue(mpc.getTimeIndex() == 1, "t_idx advances to 1 after a successful step");
    expectTrue(u.allFinite(), "applied control is finite");

    // 2) A failed step (NaN measurement) still advances the clock by one.
    Eigen::VectorXd x_bad = x;
    x_bad(7) = std::numeric_limits<double>::quiet_NaN();
    bool ok_bad = mpc.stepOnce(x_bad, u);
    expectTrue(!ok_bad, "stepOnce reports failure for a NaN measured state");
    expectTrue(mpc.getTimeIndex() == 2,
               "t_idx advances to 2 after a FAILED step (reference stays in sync with sim time)");

    // 3) Recovery: a valid state afterwards succeeds and keeps counting.
    robot.setState(robot.x_ref_full_[0]);
    robot.getState(x);
    bool ok_again = mpc.stepOnce(x, u);
    expectTrue(ok_again, "stepOnce succeeds again after a failure");
    expectTrue(mpc.getTimeIndex() == 3, "t_idx advances to 3");

    if (g_failures > 0) {
        std::cerr << g_failures << " check(s) failed." << std::endl;
        return 1;
    }
    std::cout << "All checks passed." << std::endl;
    return 0;
}
