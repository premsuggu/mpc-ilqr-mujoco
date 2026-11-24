// Unit test (RobotUtils only, MuJoCo + Eigen): actuator-aware gravity compensation and the
// control reference (docs/work-log.md Phase 31).
//
// RobotUtils::computeGravComp() must return the CONTROL that makes each actuator produce its
// joint's qfrc_bias, by inverting MuJoCo's affine actuator law
//     force = gain0*ctrl + bias0 + bias1*q + bias2*qdot.
// For <motor> that is qfrc_bias itself; for <position kp kv> it is a joint target.
// With setControlReferenceJointPosition(true), u_ref must be the reference joint positions.
//
// Uses a tiny two-link arm written to a temp file, so it needs no robot assets.

#include "ilqr/robot_utils.hpp"
#include <mujoco/mujoco.h>
#include <Eigen/Dense>
#include <cmath>
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <string>

namespace {

int g_failures = 0;

void expectTrue(bool cond, const std::string& msg) {
    std::cout << (cond ? "[PASS] " : "[FAIL] ") << msg << std::endl;
    if (!cond) ++g_failures;
}

std::string armXml(const std::string& actuators) {
    return R"(<mujoco><option timestep="0.01" gravity="0 0 -9.81"/>
  <worldbody>
    <body name="link1" pos="0 0 1">
      <joint name="j1" type="hinge" axis="0 1 0" range="-2 2"/>
      <geom type="capsule" fromto="0 0 0 0.4 0 0" size="0.03" mass="2"/>
      <body name="link2" pos="0.4 0 0">
        <joint name="j2" type="hinge" axis="0 1 0" range="-2 2"/>
        <geom type="capsule" fromto="0 0 0 0.3 0 0" size="0.03" mass="1"/>
      </body>
    </body>
  </worldbody>
  <actuator>)" + actuators + R"(</actuator></mujoco>)";
}

std::string writeTemp(const std::string& name, const std::string& text) {
    auto p = std::filesystem::temp_directory_path() / name;
    std::ofstream(p) << text;
    return p.string();
}

// Joint force each actuator actually produces for control u at state x.
Eigen::VectorXd actuatorForce(RobotUtils& r, const Eigen::VectorXd& x, const Eigen::VectorXd& u) {
    mjModel* m = r.model();
    mjData* d = mj_makeData(m);
    for (int i = 0; i < m->nq; ++i) d->qpos[i] = x(i);
    for (int i = 0; i < m->nv; ++i) d->qvel[i] = x(m->nq + i);
    for (int i = 0; i < m->nu; ++i) d->ctrl[i] = u(i);
    mj_forward(m, d);
    Eigen::VectorXd f(m->nu);
    for (int i = 0; i < m->nu; ++i) f(i) = d->qfrc_actuator[m->jnt_dofadr[m->actuator_trnid[2 * i]]];
    mj_deleteData(d);
    return f;
}

Eigen::VectorXd bias(RobotUtils& r, const Eigen::VectorXd& x) {
    mjModel* m = r.model();
    mjData* d = mj_makeData(m);
    for (int i = 0; i < m->nq; ++i) d->qpos[i] = x(i);
    for (int i = 0; i < m->nv; ++i) d->qvel[i] = x(m->nq + i);
    mj_forward(m, d);
    Eigen::VectorXd b(m->nu);
    for (int i = 0; i < m->nu; ++i) b(i) = d->qfrc_bias[m->jnt_dofadr[m->actuator_trnid[2 * i]]];
    mj_deleteData(d);
    return b;
}

}  // namespace

int main() {
    // A moving, non-trivial state (velocity terms matter for the kv part of the law).
    Eigen::VectorXd x(4);
    x << 0.3, -0.5, 0.7, -1.1;

    // (a) motors: grav comp == qfrc_bias (historical behavior)
    {
        RobotUtils r;
        std::string path = writeTemp("ilqr_test_arm_motor.xml",
                                     armXml(R"(<motor joint="j1" ctrlrange="-100 100"/>
                                               <motor joint="j2" ctrlrange="-100 100"/>)"));
        expectTrue(r.loadModel(path, "link1", "link2"), "(a) motor model loads");
        r.setState(x);
        Eigen::VectorXd u;
        r.computeGravComp(u);
        double err = (u - bias(r, x)).cwiseAbs().maxCoeff();
        expectTrue(err == 0.0, "(a) motor: computeGravComp == qfrc_bias exactly (max diff " +
                                   std::to_string(err) + ")");
    }

    // (b) position servos: the returned TARGETS make the actuators produce qfrc_bias
    {
        RobotUtils r;
        std::string path = writeTemp("ilqr_test_arm_position.xml",
                                     armXml(R"(<position joint="j1" kp="150" kv="3" ctrlrange="-2 2"/>
                                               <position joint="j2" kp="80" kv="1" ctrlrange="-2 2"/>)"));
        expectTrue(r.loadModel(path, "link1", "link2"), "(b) position model loads");
        r.setState(x);
        Eigen::VectorXd u;
        r.computeGravComp(u);
        Eigen::VectorXd f = actuatorForce(r, x, u);
        double err = (f - bias(r, x)).cwiseAbs().maxCoeff();
        expectTrue(err < 1e-9, "(b) position: actuator force at returned targets == qfrc_bias (max diff " +
                                   std::to_string(err) + ")");
        expectTrue((u - x.head(2)).cwiseAbs().maxCoeff() > 1e-3,
                   "(b) position: targets differ from the current joint angles (sag compensation)");

        // (c) control reference = reference joint positions
        std::string q = writeTemp("ilqr_test_arm_q.csv", "0.25,-0.4\n0.35,-0.6\n");
        std::string v = writeTemp("ilqr_test_arm_v.csv", "0,0\n0,0\n");
        r.setControlReferenceJointPosition(true);
        expectTrue(r.loadReferences(q, v), "(c) references load");
        bool ok = r.u_ref_full_.size() == 2 &&
                  std::abs(r.u_ref_full_[0](0) - 0.25) < 1e-12 && std::abs(r.u_ref_full_[0](1) + 0.4) < 1e-12 &&
                  std::abs(r.u_ref_full_[1](0) - 0.35) < 1e-12 && std::abs(r.u_ref_full_[1](1) + 0.6) < 1e-12;
        expectTrue(ok, "(c) joint_position control reference: u_ref == reference joint positions");

        RobotUtils r0;
        r0.loadModel(path, "link1", "link2");
        r0.loadReferences(q, v);
        expectTrue(r0.u_ref_full_.size() == 2 && r0.u_ref_full_[1].isZero(0.0),
                   "(c) default control reference is zero");
    }

    if (g_failures == 0) {
        std::cout << "All checks passed." << std::endl;
        return 0;
    }
    std::cout << g_failures << " check(s) FAILED." << std::endl;
    return 1;
}
