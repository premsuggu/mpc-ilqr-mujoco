#pragma once
// Settings for the "plant" simulation used to test the MPC under realistic conditions
// (docs/work-log.md Phase 35, Phase D). YAML section `plant:`; every default reproduces the
// plain simulation exactly (the plant is then the planner's own model, stepped the same way).

#include <Eigen/Dense>
#include <string>
#include <vector>

struct PlantPush {
    double t_start = 0.0;     // s
    double duration = 0.0;    // s
    std::string body;         // body the force acts on (at its centre of mass)
    Eigen::Vector3d force = Eigen::Vector3d::Zero();  // N, world frame
};

struct PlantSettings {
    bool enabled = false;          // simulate a separate plant (else: the planner's own mjData)
    double mass_scale = 1.0;       // every body mass and inertia x this (CoM positions unchanged)
    double friction_scale = 1.0;   // every geom's sliding friction x this
    double qpos_noise_std = 0.0;   // measurement noise: base position (m), base orientation (rad,
                                   // small random rotation), joint angles (rad)
    double qpos_joint_noise_std = -1.0;  // joint-angle noise (rad); < 0 = same as qpos_noise_std
                                         // (encoders are usually far better than the base estimate)
    double qvel_noise_std = 0.0;   // measurement noise on every velocity (m/s, rad/s)
    int control_delay_steps = 0;   // the plant applies the command from this many MPC steps ago
    unsigned seed = 1;             // noise random seed
    std::vector<PlantPush> pushes; // external force pulses
};
