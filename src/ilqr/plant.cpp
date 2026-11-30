#include "ilqr/plant.hpp"

#include <cmath>
#include <iostream>
#include <stdexcept>

Plant::Plant(const PlantSettings& settings, const std::string& model_path,
             const std::string& left_foot, const std::string& right_foot,
             double physics_dt, const double gravity[3], double impratio)
    : s_(settings), rng_(settings.seed) {
    if (!robot_.loadModel(model_path, left_foot, right_foot)) return;
    robot_.setContactImpratio(impratio);
    robot_.setTimeStep(physics_dt);
    robot_.setGravity(gravity[0], gravity[1], gravity[2]);

    mjModel* m = robot_.model();
    if (s_.mass_scale != 1.0) {
        for (int b = 0; b < m->nbody; ++b) {
            m->body_mass[b] *= s_.mass_scale;
            for (int k = 0; k < 3; ++k) m->body_inertia[3 * b + k] *= s_.mass_scale;
        }
    }
    if (s_.friction_scale != 1.0) {
        for (int g = 0; g < m->ngeom; ++g) m->geom_friction[3 * g] *= s_.friction_scale;
    }
    if (s_.mass_scale != 1.0 || s_.friction_scale != 1.0) {
        mj_setConst(m, robot_.data());  // recompute mass-dependent derived constants
    }
    for (const PlantPush& p : s_.pushes) {
        const int id = mj_name2id(m, mjOBJ_BODY, p.body.c_str());
        if (id < 0) throw std::runtime_error("plant push: unknown body '" + p.body + "'");
        push_body_.push_back(id);
    }
    ok_ = true;
    std::cout << "Plant: mass x" << s_.mass_scale << " (total " << totalMass() << " kg), friction x"
              << s_.friction_scale << ", noise qpos " << s_.qpos_noise_std << " / qvel "
              << s_.qvel_noise_std << ", delay " << s_.control_delay_steps << " step(s), "
              << s_.pushes.size() << " push(es)" << std::endl;
}

Eigen::VectorXd Plant::trueState() const {
    Eigen::VectorXd x;
    robot_.getState(x);
    return x;
}

Eigen::VectorXd Plant::measure() {
    Eigen::VectorXd x = trueState();
    const double joint_std = s_.qpos_joint_noise_std < 0.0 ? s_.qpos_noise_std : s_.qpos_joint_noise_std;
    if (s_.qpos_noise_std <= 0.0 && joint_std <= 0.0 && s_.qvel_noise_std <= 0.0) return x;
    const mjModel* m = robot_.model();
    std::normal_distribution<double> nq(0.0, s_.qpos_noise_std), nv(0.0, s_.qvel_noise_std);
    if (s_.qpos_noise_std > 0.0) {
        // Floating base (free joint first): position + small body-frame rotation.
        for (int i = 0; i < 3; ++i) x(i) += nq(rng_);
        mjtNum quat[4] = {x(3), x(4), x(5), x(6)};
        mjtNum rotvec[3] = {nq(rng_), nq(rng_), nq(rng_)};
        mju_quatIntegrate(quat, rotvec, 1.0);
        mju_normalize4(quat);
        for (int i = 0; i < 4; ++i) x(3 + i) = quat[i];
    }
    if (joint_std > 0.0) {
        std::normal_distribution<double> nj(0.0, joint_std);
        for (int i = 7; i < m->nq; ++i) x(i) += nj(rng_);
    }
    if (s_.qvel_noise_std > 0.0) {
        for (int i = 0; i < m->nv; ++i) x(m->nq + i) += nv(rng_);
    }
    return x;
}

void Plant::exportIntegrationState(std::vector<mjtNum>& state) const {
    const int spec = mjSTATE_INTEGRATION;
    state.resize(mj_stateSize(robot_.model(), spec));
    mj_getState(robot_.model(), robot_.data(), state.data(), spec);
}

void Plant::step(const Eigen::VectorXd& u_cmd, int step, double mpc_dt, int substeps) {
    if (pipeline_.empty()) {
        for (int i = 0; i < s_.control_delay_steps; ++i) pipeline_.push_back(u_cmd);
    }
    pipeline_.push_back(u_cmd);
    u_applied_ = pipeline_.front();
    pipeline_.pop_front();

    mjData* d = robot_.data();
    const double t = step * mpc_dt;
    for (size_t k = 0; k < s_.pushes.size(); ++k) {  // clear, then add (pushes may share a body)
        for (int i = 0; i < 3; ++i) d->xfrc_applied[6 * push_body_[k] + i] = 0.0;
    }
    for (size_t k = 0; k < s_.pushes.size(); ++k) {
        const PlantPush& p = s_.pushes[k];
        if (t >= p.t_start - 1e-12 && t < p.t_start + p.duration - 1e-12) {
            for (int i = 0; i < 3; ++i) d->xfrc_applied[6 * push_body_[k] + i] += p.force(i);
        }
    }

    robot_.setControl(u_applied_);
    for (int i = 0; i < substeps; ++i) robot_.step();
}

double Plant::totalMass() const {
    const mjModel* m = robot_.model();
    double total = 0.0;
    for (int b = 0; b < m->nbody; ++b) total += m->body_mass[b];
    return total;
}
