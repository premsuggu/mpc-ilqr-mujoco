// White-box consistency test: the cost GRADIENT the backward pass descends (iLQR::lx_/lu_, built
// by computeCostQuadratics()) must match the gradient of the cost VALUE the line search scores
// (iLQR::computeTotalCost()), at every horizon node including the terminal one.
//
// This guards the whole bug class found repeatedly in this codebase (docs/work-log.md Phases 16,
// 20, 30): a term present in the value but missing/different in the gradient (or vice versa), so
// the solver optimizes one objective while accepting/rejecting steps by another. Phase 30 adds:
// terminal joint_vel/velocity derivatives that were missing, and the terminal walk cost using a
// different velocity than its gradient.
//
// Method: central finite differences of computeTotalCost() w.r.t. each state/control entry of
// one node at a time, compared to lx_[t]/lu_[t]. The floating-base quaternion is compared along
// the three rotational tangent directions only (q * exp(h e_i)), because MuJoCo FK normalizes
// quaternions while the symbolic Pinocchio expressions do not -- derivatives along the
// non-unit (radial) direction are meaningless for a unit quaternion and legitimately differ.
//
// Known, documented approximations are excluded explicitly rather than silently:
//  - walk, balance: the gradient treats the standing factor S(z) as a constant -> skip index 2
//    (base z). Balance is checked against the FROZEN support anchor (Phase 30 / Step B): before
//    that fix the anchor moved with the scored trajectory, so value and gradient disagreed.
//
// Run from the repo root (loads config_h1.yaml, the H1 MJCF and URDF by relative path).

#include "ilqr/ilqr.hpp"
#include <mujoco/mujoco.h>
#include "ilqr/config.hpp"
#include "ilqr/robot_utils.hpp"
#include <Eigen/Dense>
#include <Eigen/Geometry>
#include <cmath>
#include <iostream>
#include <algorithm>
#include <random>
#include <string>

// Friend of iLQR (see include/ilqr/ilqr.hpp): exposes just what this test needs.
class iLQRTestAccess {
public:
    static void setNominal(iLQR& s, const std::vector<Eigen::VectorXd>& xs,
                           const std::vector<Eigen::VectorXd>& us,
                           const std::vector<Eigen::Vector3d>& height_ref) {
        s.xbar_ = xs;
        s.ubar_ = us;
        s.height_ref_ = height_ref;
    }
    static void buildQuadratics(iLQR& s, const std::vector<Eigen::VectorXd>& x_ref,
                                const std::vector<Eigen::VectorXd>& u_ref) {
        s.updateSupportAnchors();  // freeze the balance anchor from this nominal, as solve() does
        s.computeCostQuadratics(x_ref, u_ref);
    }
    static double cost(iLQR& s, const std::vector<Eigen::VectorXd>& xs,
                       const std::vector<Eigen::VectorXd>& us,
                       const std::vector<Eigen::VectorXd>& x_ref,
                       const std::vector<Eigen::VectorXd>& u_ref) {
        return s.computeTotalCost(xs, us, x_ref, u_ref);
    }
    static Eigen::Vector2d footPoint(const iLQR& s, const Eigen::VectorXd& x, int ee) {
        return s.footSupportPoint(x, ee);
    }
    static void updatePlanted(iLQR& s, const Eigen::VectorXd& x0) { s.updatePlantedFeet(x0); }
    static void updatePlacement(iLQR& s, const Eigen::VectorXd& x0) { s.updatePlacementOffset(x0); }
    static Eigen::Vector2d gaitXY(const iLQR& s, int t, int ee) {
        return ee == 0 ? s.support_anchor_[t].gait_xy_l : s.support_anchor_[t].gait_xy_r;
    }
    static Eigen::Vector3d plantedPos(const iLQR& s, int ee) { return s.planted_pos_[ee]; }
    static double gaitTarget(const iLQR& s, int ee, int t_abs, bool& swing) {
        return s.gaitTargetHeight(ee, t_abs, swing);
    }
    static bool balanceTarget(const iLQR& s, int t, const Eigen::Vector2d& cp, Eigen::Vector2d& pcp) {
        return s.balanceTarget(t, cp, pcp);
    }
    static const std::vector<Eigen::VectorXd>& lx(const iLQR& s) { return s.lx_; }
    static const std::vector<Eigen::VectorXd>& lu(const iLQR& s) { return s.lu_; }
};

namespace {

int g_failures = 0;

void expectTrue(bool cond, const std::string& msg) {
    std::cout << (cond ? "[PASS] " : "[FAIL] ") << msg << std::endl;
    if (!cond) ++g_failures;
}

struct Weights {
    double posture = 50, posture_term = 100, control = 0.01, height = 100, vel = 0,
           joint_vel = 0, upright = 0, balance = 0, pelvis_feet = 0, walk = 0, speed_goal = 0,
           foot_anchor = 0, gait = 0;
};

void applyWeights(RobotUtils& robot, Config& cfg, const Weights& w) {
    cfg.mpc.costs.W_posture = w.posture;
    cfg.mpc.costs.W_posture_terminal = w.posture_term;
    cfg.mpc.costs.R_control = w.control;
    cfg.buildCostMatrices(robot.nx(), robot.nu(), robot.nq());
    robot.setCostWeights(cfg.Q, cfg.R, cfg.Qf);
    robot.setHeightWeight(w.height);
    robot.setVelocityWeight(w.vel);
    robot.setJointVelWeight(w.joint_vel);
    robot.setUprightWeight(w.upright);
    robot.setBalanceWeight(w.balance);
    robot.setPelvisFeetWeight(w.pelvis_feet);
    robot.setWalkWeight(w.walk);
    robot.setSpeedGoal(w.speed_goal);
    robot.setFootAnchorWeight(w.foot_anchor);
    robot.setGaitWeight(w.gait);
}

// Unit quaternion (MuJoCo [w,x,y,z] at x(3..6)) rotated by angle h about body axis `axis`.
Eigen::VectorXd rotateBase(const Eigen::VectorXd& x, int axis, double h) {
    Eigen::Quaterniond q(x(3), x(4), x(5), x(6));
    Eigen::Vector3d e = Eigen::Vector3d::Zero();
    e(axis) = 1.0;
    Eigen::Quaterniond qn = (q * Eigen::Quaterniond(Eigen::AngleAxisd(h, e))).normalized();
    Eigen::VectorXd y = x;
    y(3) = qn.w(); y(4) = qn.x(); y(5) = qn.y(); y(6) = qn.z();
    return y;
}

// Compares FD(computeTotalCost) to lx_/lu_ for every node. Returns max relative error seen.
double checkScenario(const std::string& name, iLQR& solver, int N, int nq, int nx, int nu,
                     std::vector<Eigen::VectorXd> xs, std::vector<Eigen::VectorXd> us,
                     const std::vector<Eigen::VectorXd>& x_ref,
                     const std::vector<Eigen::VectorXd>& u_ref,
                     const std::vector<Eigen::Vector3d>& h_ref, const std::vector<int>& skip_idx,
                     double tol = 1e-4) {
    iLQRTestAccess::setNominal(solver, xs, us, h_ref);
    iLQRTestAccess::buildQuadratics(solver, x_ref, u_ref);
    const auto lx = iLQRTestAccess::lx(solver);
    const auto lu = iLQRTestAccess::lu(solver);

    const double h = 1e-6;
    double worst = 0.0;
    std::string worst_where;
    std::vector<std::pair<double, std::string>> errs;
    auto record = [&](double analytic, double numeric, const std::string& where) {
        double err = std::abs(analytic - numeric) / std::max(1.0, std::abs(numeric));
        if (err > worst) { worst = err; worst_where = where; }
        if (err > 1e-6) {
            errs.push_back({err, where + " analytic=" + std::to_string(analytic) +
                                     " numeric=" + std::to_string(numeric)});
        }
    };
    auto skipped = [&](int i) {
        for (int s : skip_idx) if (s == i) return true;
        return false;
    };

    for (int t = 0; t <= N; ++t) {
        // Non-quaternion state entries
        for (int i = 0; i < nx; ++i) {
            if ((i >= 3 && i <= 6) || skipped(i)) continue;
            auto xp = xs, xm = xs;
            xp[t](i) += h;
            xm[t](i) -= h;
            double num = (iLQRTestAccess::cost(solver, xp, us, x_ref, u_ref) -
                          iLQRTestAccess::cost(solver, xm, us, x_ref, u_ref)) / (2 * h);
            record(lx[t](i), num, "t=" + std::to_string(t) + " x[" + std::to_string(i) + "]");
        }
        // Quaternion block: rotational tangent directions only
        for (int axis = 0; axis < 3; ++axis) {
            auto xp = xs, xm = xs;
            xp[t] = rotateBase(xs[t], axis, h);
            xm[t] = rotateBase(xs[t], axis, -h);
            double num = (iLQRTestAccess::cost(solver, xp, us, x_ref, u_ref) -
                          iLQRTestAccess::cost(solver, xm, us, x_ref, u_ref)) / (2 * h);
            double ana = lx[t].segment(3, 4).dot((xp[t].segment(3, 4) - xm[t].segment(3, 4)) / (2 * h));
            record(ana, num, "t=" + std::to_string(t) + " quat-axis " + std::to_string(axis));
        }
        // Controls
        if (t < N) {
            for (int j = 0; j < nu; ++j) {
                auto up = us, um = us;
                up[t](j) += h;
                um[t](j) -= h;
                double num = (iLQRTestAccess::cost(solver, xs, up, x_ref, u_ref) -
                              iLQRTestAccess::cost(solver, xs, um, x_ref, u_ref)) / (2 * h);
                record(lu[t](j), num, "t=" + std::to_string(t) + " u[" + std::to_string(j) + "]");
            }
        }
    }
    std::sort(errs.begin(), errs.end(), [](auto& a, auto& b) { return a.first > b.first; });
    for (size_t k = 0; k < std::min<size_t>(errs.size(), 6); ++k)
        std::cout << "    err " << errs[k].first << " at " << errs[k].second << std::endl;
    expectTrue(worst < tol, name + ": gradient matches FD of cost value at all nodes incl. "
               "terminal (max rel err " + std::to_string(worst) + " at " + worst_where + ")");
    return worst;
}

}  // namespace

int main() {
    Config cfg = loadConfigFromFile("config_h1.yaml");

    RobotUtils robot;
    if (!robot.loadModel(cfg.model_path, cfg.left_foot_body_name, cfg.right_foot_body_name)) {
        std::cerr << "Failed to load model (run from the repo root)" << std::endl;
        return 1;
    }
    robot.setLeftFootBodyName(cfg.left_foot_body_name);
    robot.setRightFootBodyName(cfg.right_foot_body_name);
    robot.setPelvisBodyName(cfg.pelvis_body_name);
    robot.setTorsoBodyName(cfg.torso_body_name);
    robot.setWaistLowerBodyName(cfg.waist_lower_body_name);
    if (!robot.loadReferences(cfg.q_ref_path, cfg.v_ref_path)) {
        std::cerr << "Failed to load references" << std::endl;
        return 1;
    }

    const int N = 4;  // short horizon: the check is per-node, and FD over every entry is O(N*nx)
    const int nq = robot.nq(), nx = robot.nx(), nu = robot.nu();
    Weights w0;
    applyWeights(robot, cfg, w0);  // weights must exist before iLQR builds its derivatives
    iLQR solver(robot, N, cfg.mpc.dt, cfg.urdf_path);
    solver.setNormParams(cfg.norm_params);
    solver.setBalanceTimeConstant(cfg.mpc.costs.balance_time_constant);

    // A generic, non-trivial trajectory around the standing reference: tilted base, perturbed
    // joints, nonzero base and joint velocities, nonzero controls -- so every residual is nonzero
    // and no term sits at a kink of its norm.
    std::mt19937 rng(42);
    std::normal_distribution<double> nd(0.0, 1.0);
    std::vector<Eigen::VectorXd> xs(N + 1), x_ref(N + 1), us(N), u_ref(N);
    std::vector<Eigen::Vector3d> h_ref(N + 1);
    for (int t = 0; t <= N; ++t) {
        x_ref[t] = robot.x_ref_full_[0];
        Eigen::VectorXd x = x_ref[t];
        x(0) += 0.03 * nd(rng);
        x(1) += 0.03 * nd(rng);
        x(2) += 0.02 * nd(rng);
        x = rotateBase(x, 0, 0.10 + 0.02 * nd(rng));
        x = rotateBase(x, 1, -0.07 + 0.02 * nd(rng));
        for (int i = 7; i < nq; ++i) x(i) += 0.05 * nd(rng);
        for (int i = nq; i < nx; ++i) x(i) = 0.3 * nd(rng);
        x(nq + 0) = 0.4 + 0.05 * nd(rng);  // clear forward velocity (walk residual nonzero)
        xs[t] = x;
        h_ref[t] = Eigen::Vector3d(0, 0, x_ref[t](2));
    }
    for (int t = 0; t < N; ++t) {
        u_ref[t] = Eigen::VectorXd::Zero(nu);
        us[t] = Eigen::VectorXd::Zero(nu);
        for (int j = 0; j < nu; ++j) us[t](j) = 5.0 * nd(rng);
    }

    // Scenario 1: every term whose gradient is meant to be exact.
    Weights w1;
    w1.vel = 5.0;
    w1.joint_vel = 0.1;
    w1.upright = 20.0;
    w1.pelvis_feet = 1.0;
    applyWeights(robot, cfg, w1);
    checkScenario("posture+control+height+velocity+joint_vel+upright+pelvis_feet", solver, N, nq,
                  nx, nu, xs, us, x_ref, u_ref, h_ref, {});

    // Scenario 2: terminal-only regressions from Phase 30, isolated (velocity + joint_vel only).
    Weights w2;
    w2.posture = 0; w2.posture_term = 0; w2.control = 0; w2.height = 0;
    w2.vel = 5.0;
    w2.joint_vel = 0.1;
    applyWeights(robot, cfg, w2);
    checkScenario("velocity+joint_vel alone (terminal node was missing its gradient)", solver, N,
                  nq, nx, nu, xs, us, x_ref, u_ref, h_ref, {});

    // Scenario 3: walk cost. S(z) is treated as constant by the gradient (documented
    // approximation), so base z (index 2) is excluded; everything else must match, including the
    // terminal node whose value previously used a different velocity than the gradient.
    Weights w3;
    w3.posture = 0; w3.posture_term = 0; w3.control = 0; w3.height = 0;
    w3.walk = 1.0;
    w3.speed_goal = 0.5;
    applyWeights(robot, cfg, w3);
    checkScenario("walk (excluding base z: S(z) held constant by design)", solver, N, nq, nx, nu,
                  xs, us, x_ref, u_ref, h_ref, {2});

    // Scenario 4: balance against the frozen support anchor (no contact schedule loaded ->
    // isStance() defaults to double stance at every node). The capture point is pushed well off
    // the ankle-to-ankle segment (forward velocity) so the residual is nonzero.
    Weights w4;
    w4.posture = 0; w4.posture_term = 0; w4.control = 0; w4.height = 0;
    w4.balance = 300.0;
    applyWeights(robot, cfg, w4);
    // Tolerance: the cost VALUE computes the CoM with MuJoCo (MJCF) while the symbolic GRADIENT
    // uses Pinocchio (URDF); the two models' CoMs differ by ~0.1-1 mm (masses 51.65 vs 51.60 kg,
    // see docs/work-log.md Phase 30). That shows up as a constant capture-point offset: measured
    // gradient errors at base velocity were exactly omega_0 (0.2) x those at base position, the
    // signature of a residual offset, not a structural bug. Bound: w_eff * 2 mm, w_eff =
    // w_balance * S^2 <= 300 * 0.3. Structural bugs of the kind found before (Phase 19: ~10.6)
    // are orders of magnitude above this.
    checkScenario("balance vs frozen support anchor (excluding base z: S(z) const by design)",
                  solver, N, nq, nx, nu, xs, us, x_ref, u_ref, h_ref, {2}, 300.0 * 0.3 * 2e-3);

    // Scenario 5: the Step-B property itself. Moving a stance foot (here: the left hip-roll
    // joint, which swings the left foot sideways) must NOT change where the anchor is during a
    // line search, i.e. the cost value must not reward relocating a planted foot.
    {
        iLQRTestAccess::setNominal(solver, xs, us, h_ref);
        iLQRTestAccess::buildQuadratics(solver, x_ref, u_ref);  // anchors frozen from xs
        const double c0 = iLQRTestAccess::cost(solver, xs, us, x_ref, u_ref);
        auto xs_moved = xs;
        for (int t = 0; t <= N; ++t) xs_moved[t](8) += 0.3;  // left_hip_roll (qpos index 8)
        const double c_moved = iLQRTestAccess::cost(solver, xs_moved, us, x_ref, u_ref);
        // Re-anchoring on the moved trajectory gives the old (Phase 18) live-foot behavior:
        iLQRTestAccess::setNominal(solver, xs_moved, us, h_ref);
        iLQRTestAccess::buildQuadratics(solver, x_ref, u_ref);
        const double c_moved_live = iLQRTestAccess::cost(solver, xs_moved, us, x_ref, u_ref);
        std::cout << "  balance cost: original=" << c0 << " foot-moved(frozen anchor)=" << c_moved
                  << " foot-moved(re-anchored, old behavior)=" << c_moved_live << std::endl;
        expectTrue(std::abs(c_moved - c_moved_live) > 1e-9,
                   "frozen anchor: moving a stance foot does not move the balance target");
    }

    // Scenario 6 (Step C): sole-center support offset. (a) the support point is the foot body
    // origin plus the offset rotated into the foot's own heading; (b) balance value and
    // gradient stay consistent with the offset active.
    {
        const Eigen::Vector2d off(0.05, 0.01);
        solver.setBalanceFootOffset(off);
        double max_err = 0.0;
        for (int t = 0; t <= N; ++t) {
            for (int ee = 0; ee < 2; ++ee) {
                const std::string& body = ee == 0 ? cfg.left_foot_body_name : cfg.right_foot_body_name;
                Eigen::Vector2d fwd = robot.computeBodyXAxis(xs[t], body).head<2>().normalized();
                Eigen::Vector2d left(-fwd.y(), fwd.x());
                Eigen::Vector2d expect = robot.computeEEPos(xs[t], ee).head<2>() + off.x() * fwd + off.y() * left;
                max_err = std::max(max_err, (iLQRTestAccess::footPoint(solver, xs[t], ee) - expect).norm());
            }
        }
        expectTrue(max_err < 1e-12, "footSupportPoint = foot origin + offset in the foot's heading");
        applyWeights(robot, cfg, w4);
        checkScenario("balance with sole-center offset (excluding base z)", solver, N, nq, nx, nu,
                      xs, us, x_ref, u_ref, h_ref, {2}, 300.0 * 0.3 * 2e-3);
        solver.setBalanceFootOffset(Eigen::Vector2d::Zero());
    }

    // Scenario 7 (Phase 32): "reference" balance target. (a) value/gradient consistent (the
    // offset is a per-node constant from the reference); (b) at the reference pose itself, at
    // rest, the target IS the reference CoM, so the balance cost is exactly zero -- while the
    // DeepMind segment target is not (H1's standing CoM sits ~2 cm behind the ankle line).
    {
        solver.setBalanceTargetReference(true);
        applyWeights(robot, cfg, w4);
        checkScenario("balance with reference target (excluding base z)", solver, N, nq, nx, nu,
                      xs, us, x_ref, u_ref, h_ref, {2}, 300.0 * 0.3 * 2e-3);

        std::vector<Eigen::VectorXd> xr(N + 1, robot.x_ref_full_[0]);
        for (auto& x : xr) x.tail(robot.nv()).setZero();
        std::vector<Eigen::VectorXd> ur(N, Eigen::VectorXd::Zero(nu));
        iLQRTestAccess::setNominal(solver, xr, ur, h_ref);
        iLQRTestAccess::buildQuadratics(solver, xr, ur);
        const double c_ref = iLQRTestAccess::cost(solver, xr, ur, xr, ur);
        solver.setBalanceTargetReference(false);
        iLQRTestAccess::buildQuadratics(solver, xr, ur);
        const double c_seg = iLQRTestAccess::cost(solver, xr, ur, xr, ur);
        std::cout << "  balance cost at the reference pose: reference target=" << c_ref
                  << " segment target=" << c_seg << std::endl;
        expectTrue(std::abs(c_ref) < 1e-12 && c_seg > 1e-6,
                   "reference target: zero balance cost at the reference pose (segment target: nonzero)");
    }

    // Scenario 8 (Step D): stance-foot anchoring cost. Value and gradient must agree exactly
    // (same foot FK in MuJoCo and Pinocchio; anchor frozen per iteration).
    {
        Weights w8;
        w8.posture = 0; w8.posture_term = 0; w8.control = 0; w8.height = 0;
        w8.foot_anchor = 1000.0;
        applyWeights(robot, cfg, w8);
        checkScenario("stance-foot anchoring (frozen planted positions)", solver, N, nq, nx, nu,
                      xs, us, x_ref, u_ref, h_ref, {});
    }

    // Scenario 9 (Step D): planted-foot memory across MPC steps. With no contact schedule both
    // feet are always in stance: the landing position must persist across consecutive steps
    // even if the measured foot has moved, and be re-planted when the MPC clock jumps.
    {
        Eigen::VectorXd x_a = x_ref[0];
        Eigen::VectorXd x_b = x_a;
        x_b(0) += 0.05;  // whole robot shifted 5 cm (feet included)
        solver.setGlobalTimeOffset(10);
        iLQRTestAccess::updatePlanted(solver, x_a);
        Eigen::Vector3d p0 = iLQRTestAccess::plantedPos(solver, 0);
        solver.setGlobalTimeOffset(11);
        iLQRTestAccess::updatePlanted(solver, x_b);
        Eigen::Vector3d p1 = iLQRTestAccess::plantedPos(solver, 0);
        expectTrue((p1 - p0).norm() < 1e-12,
                   "consecutive stance step: foot stays anchored where it landed (slip is resisted)");
        solver.setGlobalTimeOffset(20);
        iLQRTestAccess::updatePlanted(solver, x_b);
        Eigen::Vector3d p2 = iLQRTestAccess::plantedPos(solver, 0);
        expectTrue(std::abs((p2 - p0).x() - 0.05) < 1e-9,
                   "non-consecutive MPC step: foot re-planted at its measured position");
        solver.setGlobalTimeOffset(0);
    }

    // Scenario 10 (Phase 33): swing-foot height (gait) cost and all-feet balance support. A
    // contact schedule with the LEFT foot in swing over absolute steps 2..10 (right always in
    // stance); the horizon starts at step 4, so every node is mid-swing for the left foot.
    {
        robot.contact_schedule_.assign(20, std::vector<int>{1, 1});
        for (int k = 2; k <= 10; ++k) robot.contact_schedule_[k][0] = 0;
        robot.setGaitStepHeight(0.05);
        solver.setGlobalTimeOffset(4);

        // (a) target height: z_ref + h * sin(pi * s), s = (t_abs - start + 1)/(len + 1)
        Weights wg;
        wg.posture = 0; wg.posture_term = 0; wg.control = 0; wg.height = 0;
        wg.gait = 500.0;
        applyWeights(robot, cfg, wg);
        bool swing = false;
        const double h_mid = iLQRTestAccess::gaitTarget(solver, 0, 6, swing);  // s = 5/10
        const double z_ref = robot.ee_pos_ref_full_[6][0](2);
        bool swing_r = true;
        iLQRTestAccess::gaitTarget(solver, 1, 6, swing_r);
        bool swing_end = false;
        const double h_end = iLQRTestAccess::gaitTarget(solver, 0, 10, swing_end);  // s = 9/10
        expectTrue(swing && !swing_r && std::abs(h_mid - (z_ref + 0.05)) < 1e-12 &&
                       std::abs(h_end - (z_ref + 0.05 * std::sin(M_PI * 0.9))) < 1e-12,
                   "gait target: apex z_ref + h at mid-swing, sin profile, stance foot has none");

        // (a2) a reference that ALREADY lifts the swing foot must not double the bump: the base
        // height is the reference foot height at the last stance step before the swing
        {
            auto saved = robot.ee_pos_ref_full_;
            for (int k = 2; k <= 10; ++k) robot.ee_pos_ref_full_[k][0](2) += 0.05;
            bool sw2 = false;
            const double h2 = iLQRTestAccess::gaitTarget(solver, 0, 6, sw2);
            expectTrue(sw2 && std::abs(h2 - (robot.ee_pos_ref_full_[1][0](2) + 0.05)) < 1e-12,
                       "gait target: base height from the last stance step (no double bump)");
            robot.ee_pos_ref_full_ = saved;
        }

        // (a3) touchdown: a foot measured 2 cm above the ground when its stance phase begins is
        // planted at the reference stance height, not pinned in the air
        {
            Eigen::VectorXd x_air = x_ref[0];
            x_air(2) += 0.02;  // whole robot 2 cm up -> both feet 2 cm above the ground
            solver.setGlobalTimeOffset(11);  // left foot lands at step 11
            iLQRTestAccess::updatePlanted(solver, x_air);
            const double pz = iLQRTestAccess::plantedPos(solver, 0)(2);
            expectTrue(std::abs(pz - robot.ee_pos_ref_full_[11][0](2)) < 1e-12 &&
                           std::abs(pz - robot.computeEEPos(x_air, 0)(2)) > 0.019,
                       "touchdown: planted height = reference stance foot height (not mid-air)");
            solver.setGlobalTimeOffset(4);
        }

        // (b) value/gradient consistency of the gait term (exact: same foot FK both sides)
        checkScenario("swing-foot height (gait)", solver, N, nq, nx, nu, xs, us, x_ref, u_ref, h_ref, {});
        robot.setGaitXYWeight(800.0);  // + foot placement (reference foot xy along the swing)
        checkScenario("swing-foot height + xy placement (gait)", solver, N, nq, nx, nu, xs, us, x_ref,
                      u_ref, h_ref, {});
        robot.setGaitXYWeight(0.0);

        // (b2) Phase 35: the numeric foot velocity computeEEVel must be d/dt of computeEEPos along the state's own velocity (MuJoCo convention: free-joint
        // linear velocity in the world frame, angular in the body frame), checked by integrating
        // qpos with mj_integratePos over a tiny step.
        {
            bool vel_ok = true;
            double worst = 0.0;
            for (int t : {0, 2}) {
                for (int ee = 0; ee < 2; ++ee) {
                    const double h = 1e-7;
                    std::vector<mjtNum> qp(xs[t].data(), xs[t].data() + nq);
                    std::vector<mjtNum> qv(xs[t].data() + nq, xs[t].data() + nx);
                    mj_integratePos(robot.model(), qp.data(), qv.data(), h);
                    Eigen::VectorXd xh = xs[t];
                    for (int i = 0; i < nq; ++i) xh(i) = qp[i];
                    const Eigen::Vector3d fd = (robot.computeEEPos(xh, ee) - robot.computeEEPos(xs[t], ee)) / h;
                    const double err = (robot.computeEEVel(xs[t], ee) - fd).norm();
                    worst = std::max(worst, err / std::max(1.0, fd.norm()));
                    vel_ok = vel_ok && err <= 1e-5 * std::max(1.0, fd.norm());
                }
            }
            std::cout << "  computeEEVel vs d/dt computeEEPos: worst rel err " << worst << std::endl;
            expectTrue(vel_ok, "computeEEVel = time derivative of computeEEPos (foot body origin)");
        }

        // (b3) adaptive foot placement (Phase 35 E, method A): a measured state whose base moves
        //      0.2 m/s faster sideways than the reference (same position) has an error of T * 0.2 m/s
        //      in y in both modes; the landing point moves by gain * that (clamped per axis), and
        //      the swing path's target by minjerk(s) of it (s = 0.4 at absolute step 5 of the
        //      2..10 swing -> 0.31744), so nothing jumps at lift-off.
        {
            const int t0 = 4;
            const Eigen::VectorXd xr = robot.x_ref_full_[t0];
            Eigen::VectorXd xm = xr;
            xm(nq + 1) += 0.2;
            const double T = cfg.mpc.costs.balance_time_constant;
            const double ramp = 10 * 0.064 - 15 * 0.0256 + 6 * 0.01024;
            for (bool vel : {false, true}) {
                solver.setFootPlacement(0.0, 0.5, 0.15, vel);
                iLQRTestAccess::updatePlacement(solver, xm);
                iLQRTestAccess::setNominal(solver, xs, us, h_ref);
                iLQRTestAccess::buildQuadratics(solver, x_ref, u_ref);
                const Eigen::Vector2d ref_xy = robot.ee_pos_ref_full_[t0 + 1][0].head<2>();
                const Eigen::Vector2d got = iLQRTestAccess::gaitXY(solver, 1, 0);
                const Eigen::Vector2d off(0.0, 0.5 * 0.2 * T);
                expectTrue((solver.placementOffset() - off).norm() < 1e-9 &&
                               (got - (ref_xy + ramp * off)).norm() < 1e-9,
                           std::string("foot placement (") + (vel ? "velocity" : "capture_point") +
                               "): landing offset gain * T * dv, swing target ramped by minjerk(s)");
            }
            solver.setFootPlacement(0.0, 5.0, 0.03, true);  // 5 * 0.2 * T > 0.03 -> clamped
            iLQRTestAccess::updatePlacement(solver, xm);
            expectTrue(std::abs(solver.placementOffset().y() - 0.03) < 1e-12 && solver.placementOffset().x() == 0.0,
                       "foot placement: per-axis clamp; forward gain 0 -> no forward offset");
            solver.setFootPlacement(0.0, 0.0, 0.15, false);
            iLQRTestAccess::updatePlacement(solver, xm);
            expectTrue(solver.placementOffset().isZero(), "foot placement: gains 0 -> no offset (default)");
            robot.setGaitXYWeight(800.0);
            solver.setFootPlacement(0.0, 0.5, 0.15, false);
            iLQRTestAccess::updatePlacement(solver, xm);
            checkScenario("swing-foot xy placement with adaptive offset (gait)", solver, N, nq, nx, nu, xs, us,
                          x_ref, u_ref, h_ref, {});
            solver.setFootPlacement(0.0, 0.0, 0.15, false);
            iLQRTestAccess::updatePlacement(solver, xm);
            robot.setGaitXYWeight(0.0);
        }

        // (c) all-feet balance support: target = midpoint of both feet even with the left
        // foot in swing (stance-only support would target the right foot alone)
        solver.setBalanceTargetReference(false);
        solver.setBalanceAllFeet(true);
        Weights wb = w4;
        applyWeights(robot, cfg, wb);
        iLQRTestAccess::setNominal(solver, xs, us, h_ref);
        iLQRTestAccess::buildQuadratics(solver, x_ref, u_ref);
        Eigen::Vector2d pcp;
        iLQRTestAccess::balanceTarget(solver, 2, Eigen::Vector2d(0.3, 0.1), pcp);
        Eigen::Vector2d mid = 0.5 * (robot.computeEEPos(xs[2], 0).head<2>() +   // swing: nominal at node
                                     robot.computeEEPos(xs[0], 1).head<2>());   // stance: anchored at phase start
        expectTrue((pcp - mid).norm() < 1e-12, "all-feet balance: target = midpoint of both feet during swing");
        checkScenario("balance, all-feet support, left foot in swing (excluding base z)", solver, N, nq, nx,
                      nu, xs, us, x_ref, u_ref, h_ref, {2}, 300.0 * 0.3 * 2e-3);
        solver.setBalanceAllFeet(false);
        solver.setGlobalTimeOffset(0);
        robot.contact_schedule_.clear();
    }

    if (g_failures > 0) {
        std::cerr << g_failures << " check(s) failed." << std::endl;
        return 1;
    }
    std::cout << "All checks passed." << std::endl;
    return 0;
}
