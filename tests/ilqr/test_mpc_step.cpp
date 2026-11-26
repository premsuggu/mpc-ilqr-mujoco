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
#include <algorithm>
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

    // 1b) Horizon cost breakdown (docs/work-log.md Phase 35): its terms add up to the solved total,
    //     and each running term is at least its node-0 value (sums of non-negative node costs).
    {
        const auto& hb = mpc.getHorizonCostBreakdown();
        const auto& b0 = mpc.getCostBreakdown();
        double sum = 0.0;
        for (const auto& kv : hb) sum += kv.second;
        const double total = mpc.getLastSolveCost();
        std::cout << "  horizon terms sum " << sum << " vs solved total " << total << std::endl;
        expectTrue(hb.count("terminal") == 1 && hb.count("posture") == 1,
                   "horizon breakdown has running and terminal terms");
        expectTrue(std::abs(sum - total) <= 1e-9 * std::max(1.0, std::abs(total)),
                   "horizon breakdown terms add up to the solved total cost");
        bool ge = true;
        for (const auto& kv : b0) {
            auto it = hb.find(kv.first);
            ge = ge && it != hb.end() && it->second >= kv.second - 1e-12;
        }
        expectTrue(ge, "every horizon term >= its node-0 value");
    }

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

    // 4) Regularization reset (docs/work-log.md Phase 35). A solve that inherits lambda = 1e6 must
    //    give exactly the same control as one starting fresh when reset_regularization is on (the
    //    default), and a different one when it is off (so the check is sensitive to lambda).
    {
        cfg.mpc.ilqr_settings.reg_max = 1e6;
        auto solve_with = [&](bool reset, double lambda0, double& lambda_after) {
            MPC m(robot, N, cfg.mpc.dt, cfg.urdf_path);
            m.configureNorms(cfg.norm_params);
            m.setBalanceTimeConstant(cfg.mpc.costs.balance_time_constant);
            const auto& s = cfg.mpc.ilqr_settings;
            m.configureSolver(s.reg_min, s.reg_max, s.reg_increase_factor, s.reg_decrease_factor,
                              s.trust_region_good, s.trust_region_poor, s.num_line_search_steps,
                              s.min_linesearch_step, s.line_search_tolerance, s.quu_regularization,
                              s.convergence_threshold);
            m.setMaxIterations(s.max_iterations);
            m.setTolerance(s.tolerance);
            m.setResetRegularization(reset);
            m.setRegularization(lambda0);
            robot.setState(robot.x_ref_full_[0]);
            Eigen::VectorXd xs(robot.nx()), us(robot.nu());
            robot.getState(xs);
            m.stepOnce(xs, us);
            lambda_after = m.getRegularization();
            return us;
        };
        expectTrue(cfg.mpc.ilqr_settings.reset_regularization,
                   "reset_regularization defaults to true when the YAML omits it");
        double l_fresh, l_inherit, l_off;
        Eigen::VectorXd u_fresh = solve_with(true, cfg.mpc.ilqr_settings.reg_min, l_fresh);
        Eigen::VectorXd u_inherit = solve_with(true, 1e6, l_inherit);
        Eigen::VectorXd u_off = solve_with(false, 1e6, l_off);
        std::cout << "  |u_inherit - u_fresh| " << (u_inherit - u_fresh).norm()
                  << ", |u_off - u_fresh| " << (u_off - u_fresh).norm()
                  << ", lambda after (fresh/inherit/off) " << l_fresh << " / " << l_inherit
                  << " / " << l_off << std::endl;
        expectTrue((u_inherit - u_fresh).norm() == 0.0,
                   "with reset, an inherited lambda = 1e6 gives the same control as a fresh solve");
        expectTrue((u_off - u_fresh).norm() > 1e-9,
                   "without reset, the inherited lambda = 1e6 changes the solve (check is sensitive)");
    }

    if (g_failures > 0) {
        std::cerr << g_failures << " check(s) failed." << std::endl;
        return 1;
    }
    std::cout << "All checks passed." << std::endl;
    return 0;
}
