// Unit tests for the realism-test plant (include/ilqr/plant.hpp, docs/work-log.md Phase 35 Phase D).
//
// 1. Default settings step exactly like RobotUtils::step() on the planner's own data (so a plant
//    run reproduces a plain run byte for byte), and the integration state round-trips into a
//    RobotUtils (setIntegrationState).
// 2. Mass / friction scaling, measurement noise (zero noise = exact state; unit quaternion;
//    std close to the setting; seeded), control delay, and push timing / effect.
// Run from the repo root.

#include "ilqr/plant.hpp"
#include "ilqr/robot_utils.hpp"
#include <cmath>
#include <deque>
#include <fstream>
#include <iostream>
#include <sstream>
#include <string>
#include <vector>

namespace {

int g_failures = 0;
const std::string kModel = "robots/h1_description/mjcf/scene_linefeet.xml";
const double kGravity[3] = {0.0, 0.0, -9.81};

void expectTrue(bool cond, const std::string& msg) {
    std::cout << (cond ? "[PASS] " : "[FAIL] ") << msg << std::endl;
    if (!cond) ++g_failures;
}

Eigen::VectorXd standingState(int nx) {
    std::ifstream f("data/h1/standing/q_standing.csv");
    std::string line;
    std::getline(f, line);
    std::stringstream ss(line);
    std::string cell;
    Eigen::VectorXd x = Eigen::VectorXd::Zero(nx);
    int i = 0;
    while (std::getline(ss, cell, ',') && i < nx) x(i++) = std::stod(cell);
    return x;
}

Eigen::VectorXd command(RobotUtils& r, int k) {
    Eigen::VectorXd u;
    r.computeGravComp(u);
    for (int i = 0; i < u.size(); ++i) u(i) += 5.0 * std::sin(0.1 * k + i);
    return u;
}

Plant makePlant(const PlantSettings& s) {
    return Plant(s, kModel, "left_ankle_link", "right_ankle_link", 0.01, kGravity, 100.0);
}

}  // namespace

int main() {
    RobotUtils robot;
    if (!robot.loadModel(kModel, "left_ankle_link", "right_ankle_link")) {
        std::cerr << "load failed (run from the repo root)" << std::endl;
        return 1;
    }
    robot.setContactImpratio(100.0);
    robot.setTimeStep(0.01);
    robot.setGravity(kGravity[0], kGravity[1], kGravity[2]);
    const int nx = robot.nx(), nq = robot.nq(), nv = robot.nv();
    const Eigen::VectorXd x0 = standingState(nx);

    // 1. Default plant == plain stepping, bit for bit, over 150 steps with varying commands.
    {
        Plant plant = makePlant(PlantSettings{});
        expectTrue(plant.ok(), "default plant loads");
        robot.setState(x0);
        plant.setState(x0);
        bool same = true;
        for (int k = 0; k < 150; ++k) {
            Eigen::VectorXd u = command(robot, k);
            robot.setControl(u);
            robot.step();
            plant.step(u, k, 0.01, 1);
            Eigen::VectorXd xr;
            robot.getState(xr);
            same = same && (xr.array() == plant.trueState().array()).all();
        }
        expectTrue(same, "default plant steps bit-identically to RobotUtils::step() (150 steps)");
        expectTrue((plant.measure().array() == plant.trueState().array()).all(),
                   "no noise: measure() == trueState()");

        std::vector<mjtNum> s;
        plant.exportIntegrationState(s);
        RobotUtils other;
        other.loadModel(kModel, "left_ankle_link", "right_ankle_link");
        other.setIntegrationState(s);
        Eigen::VectorXd xo;
        other.getState(xo);
        expectTrue((xo.array() == plant.trueState().array()).all(),
                   "integration state round-trips into RobotUtils::setIntegrationState");
    }

    // 2a. Mass and friction scaling.
    {
        Plant nominal = makePlant(PlantSettings{});
        PlantSettings s;
        s.mass_scale = 1.1;
        s.friction_scale = 0.6;
        Plant scaled = makePlant(s);
        expectTrue(std::abs(scaled.totalMass() - 1.1 * nominal.totalMass()) < 1e-9 * nominal.totalMass(),
                   "mass_scale 1.1 -> total mass x1.1");
        bool fric = true, inertia = true;
        for (int g = 0; g < nominal.model()->ngeom; ++g) {
            fric = fric && std::abs(scaled.model()->geom_friction[3 * g] -
                                    0.6 * nominal.model()->geom_friction[3 * g]) < 1e-12;
        }
        for (int b = 0; b < nominal.model()->nbody * 3; ++b) {
            inertia = inertia && std::abs(scaled.model()->body_inertia[b] -
                                          1.1 * nominal.model()->body_inertia[b]) < 1e-12;
        }
        expectTrue(fric, "friction_scale 0.6 -> every geom's sliding friction x0.6");
        expectTrue(inertia, "mass_scale also scales body inertias");
    }

    // 2b. Measurement noise.
    {
        PlantSettings s;
        s.qpos_noise_std = 0.01;
        s.qvel_noise_std = 0.05;
        s.seed = 7;
        Plant a = makePlant(s), b = makePlant(s);
        a.setState(x0);
        b.setState(x0);
        const int n = 4000;
        double sum_j = 0, sum2_j = 0, sum2_v = 0, worst_qnorm = 0;
        bool repeat = true;
        for (int k = 0; k < n; ++k) {
            Eigen::VectorXd ma = a.measure(), mb = b.measure();
            repeat = repeat && (ma.array() == mb.array()).all();
            worst_qnorm = std::max(worst_qnorm, std::abs(ma.segment(3, 4).norm() - 1.0));
            const double dj = ma(10) - x0(10), dv = ma(nq + 8) - x0(nq + 8);
            sum_j += dj;
            sum2_j += dj * dj;
            sum2_v += dv * dv;
        }
        const double std_j = std::sqrt(sum2_j / n), std_v = std::sqrt(sum2_v / n);
        std::cout << "  joint noise std " << std_j << " (0.01), velocity noise std " << std_v
                  << " (0.05), mean " << sum_j / n << std::endl;
        expectTrue(std::abs(std_j - 0.01) < 0.001 && std::abs(std_v - 0.05) < 0.005 &&
                       std::abs(sum_j / n) < 0.001,
                   "noise std within 10% of the setting, zero mean");
        expectTrue(worst_qnorm < 1e-12, "noisy base quaternion stays unit-norm");
        expectTrue(repeat, "same seed -> same noise sequence");
        expectTrue((a.trueState().array() == x0.array()).all(), "measuring does not change the true state");
    }

    // 2c. Control delay of 2 steps: applied command k = command k-2 (first command fills the pipe).
    {
        PlantSettings s;
        s.control_delay_steps = 2;
        Plant p = makePlant(s);
        p.setState(x0);
        std::vector<Eigen::VectorXd> cmds;
        bool ok = true;
        for (int k = 0; k < 6; ++k) {
            Eigen::VectorXd u = Eigen::VectorXd::Constant(robot.nu(), 1.0 + k);
            cmds.push_back(u);
            p.step(u, k, 0.01, 1);
            const Eigen::VectorXd& expect = cmds[std::max(0, k - 2)];
            ok = ok && (p.lastAppliedControl().array() == expect.array()).all();
        }
        expectTrue(ok, "control_delay_steps 2: applied command lags by 2 steps");
    }

    // 2d. Push: force on the pelvis during [0.05, 0.10) s only, and the base is pushed along +y.
    {
        PlantSettings s;
        PlantPush push;
        push.t_start = 0.05;
        push.duration = 0.05;
        push.body = "pelvis";
        push.force = Eigen::Vector3d(0.0, 400.0, 0.0);
        s.pushes.push_back(push);
        Plant p = makePlant(s), q = makePlant(PlantSettings{});
        p.setState(x0);
        q.setState(x0);
        const int pelvis = mj_name2id(p.model(), mjOBJ_BODY, "pelvis");
        bool timing = true;
        for (int k = 0; k < 15; ++k) {
            Eigen::VectorXd u = command(robot, k);
            p.step(u, k, 0.01, 1);
            q.step(u, k, 0.01, 1);
            const bool on = k >= 5 && k < 10;
            timing = timing && (p.data()->xfrc_applied[6 * pelvis + 1] == (on ? 400.0 : 0.0));
        }
        expectTrue(timing, "push force present exactly during its window");
        const double dvy = p.trueState()(nq + 1) - q.trueState()(nq + 1);
        std::cout << "  base vy difference after the push: " << dvy << " m/s" << std::endl;
        expectTrue(dvy > 0.1, "push moves the base along +y");
    }

    // 3. Delay compensation (Phase 35 E): with a perfect model and a 2-step plant delay, the state
    //    predicted at step k through the 2 commands in flight (RobotUtils::predictThrough, planner
    //    live data = plant integration state with the measured qpos/qvel, as in main) equals the
    //    plant's true state at step k+2, bit for bit.
    {
        PlantSettings s;
        s.control_delay_steps = 2;
        Plant p = makePlant(s);
        p.setState(x0);
        RobotUtils planner;
        planner.loadModel(kModel, "left_ankle_link", "right_ankle_link");
        planner.setContactImpratio(100.0);
        planner.setTimeStep(0.01);
        planner.setGravity(kGravity[0], kGravity[1], kGravity[2]);
        std::vector<Eigen::VectorXd> cmds, predicted, truth;
        std::deque<Eigen::VectorXd> in_flight;
        std::vector<mjtNum> st;
        for (int k = 0; k < 40; ++k) {
            truth.push_back(p.trueState());
            p.exportIntegrationState(st);
            planner.setIntegrationState(st);
            predicted.push_back(planner.predictThrough(p.trueState(), in_flight));
            Eigen::VectorXd u = command(robot, k);
            in_flight.push_back(u);
            if (in_flight.size() > 2) in_flight.pop_front();
            p.step(u, k, 0.01, 1);
        }
        bool exact = true;
        for (int k = 2; k + 2 < 40; ++k) exact = exact && (predicted[k].array() == truth[k + 2].array()).all();
        expectTrue(exact, "delay compensation: predicted state at k == true plant state at k+2 (exact model)");
        expectTrue((planner.predictThrough(x0, std::deque<Eigen::VectorXd>{}).array() == x0.array()).all(),
                   "predictThrough with no commands returns the state unchanged");
    }

    if (g_failures > 0) {
        std::cerr << g_failures << " check(s) failed." << std::endl;
        return 1;
    }
    std::cout << "All checks passed." << std::endl;
    return 0;
}
