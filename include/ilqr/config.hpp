#pragma once

#include <string>
#include <vector>
#include <map>
#include <yaml-cpp/yaml.h>
#include <Eigen/Dense>
#include "ilqr/norm.hpp"
#include "ilqr/plant_settings.hpp"

// Struct to hold cost function weights
struct CostWeights {
    // Posture cost: penalises joint angles qpos[7:nq] from reference (Quadratic)
    double W_posture;           // Running cost weight
    double W_posture_terminal;  // Terminal cost weight
    double W_position;          // Base XY position (qpos[0:2]) tracking weight; 0.0 by default
                                 // to match every existing config's behavior (posture cost
                                 // excludes base pose per DeepMind's convention -- see
                                 // Config::buildCostMatrices() and docs/work-log.md Phase 26).

    // Control regularization (R matrix, Quadratic)
    double R_control;

    // Task-specific weights (used by addXxxCostDerivatives in ilqr.cpp)
    double W_height, W_vel, W_joint_vel;
    double W_upright, w_balance;
    double W_pelvis_feet;        // DeepMind "Pelvis/Feet" = 1.0
    double W_foot_anchor;        // Stance-foot anchoring (keep planted feet where they landed); 0 = off
    // Swing-foot height (gait) cost, MJPC-style: during each swing phase of the contact schedule
    // the foot body height tracks z_ref + gait_step_height * sin(pi * s), s in (0,1). 0 = off.
    double W_gait = 0.0;
    double gait_step_height = 0.05;
    // Swing-foot horizontal tracking of the reference foot xy (foot placement); 0 = off.
    double W_gait_xy = 0.0;
    double foot_placement_gain = 0.0;    // adaptive foot placement (Phase 35 E), lateral; 0 = off
    double foot_placement_gain_x = 0.0;  // forward gain (default 0, see iLQR::updatePlacementOffset)
    double foot_placement_max = 0.15;    // m, per-axis clamp of the landing-point shift
    std::string foot_placement_mode = "capture_point";  // or "velocity"
    // Balance support (YAML `balance_support`): "stance" (default: target on the stance feet
    // only) or "all_feet" (MJPC legged gaits: target = midpoint of both feet at every node).
    std::string balance_support = "stance";
    double W_walk;               // DeepMind "Walk" = 1.0
    double speed_goal;           // Target forward speed (m/s); 0.0 = standing task
    double balance_time_constant;
    // Balance support anchor offset, in each foot body's own frame (x forward, y left), from the
    // foot body origin (e.g. H1's ankle joint) to the sole's center of support. YAML
    // `balance_foot_offset: [x, y]`, default [0, 0] (= old ankle-origin behavior). For H1 the sole
    // center is ~5 cm forward of the ankle origin (docs/work-log.md Phase 30).
    double balance_foot_offset_x;
    double balance_foot_offset_y;  // omega_0: capture point time constant (0.2s stand, 0.3s walk)
    // Balance target (YAML `balance_target`): "segment" (default, DeepMind: projection of the
    // capture point onto the stance-foot segment) or "reference" (that projection plus the
    // offset the REFERENCE pose keeps between its CoM and its own stance-foot segment, so
    // postures whose CoM is not on the ankle line -- e.g. T-pose -- are balanced where the
    // reference holds them). docs/work-log.md Phase 32.
    std::string balance_target = "segment";
};

// Struct to hold MPC parameters
struct MpcParams {
    int horizon;
    double dt, physics_dt;
    std::vector<double> gravity;
    int sim_steps;
    double contact_impratio;
    // "zero" (default, torque actuators) or "joint_position" (position-servo actuators)
    std::string control_reference = "zero";
    // Delay compensation (Phase 35 E): the controller's estimate of its command latency in MPC
    // steps. > 0: plan from the measured state predicted that many steps ahead through the
    // commands already in flight, with the reference clock shifted to match. Default 0 (off).
    int delay_compensation_steps = 0;
    CostWeights costs;
    double joint_limit_weight;
    double torque_limit_weight;
    
    // iLQR solver settings
    struct ILQRSettings {
        double initial_regularization;
        // Reset the regularization to reg_min at the start of every solve (every MPC step).
        // Without it lambda carries over between MPC steps and can ratchet to reg_max, where each
        // step is microscopic and the relative-change test stops the solve after one iteration
        // (a stall that looks like convergence; docs/work-log.md Phase 35).
        bool reset_regularization = true;
        // Worker threads per solve (FD linearization, cost derivatives, line-search candidates).
        // 0 = all hardware threads, 1 = single-threaded. Results are bit-identical for any value
        // (docs/work-log.md Phase 35, Phase B).
        int num_threads = 0;
        // Closed-loop warm start (Phase 35 E): see iLQR::setWarmStartFeedback. Default off.
        bool warm_start_feedback = false;
        int max_iterations;
        double tolerance;
        double reg_min;
        double reg_max;
        double reg_increase_factor;
        double reg_decrease_factor;
        double trust_region_good;
        double trust_region_poor;
        int num_line_search_steps;        // Number of line search candidates
        double min_linesearch_step;       // Minimum line search step size
        double line_search_tolerance;
        double quu_regularization;
        double convergence_threshold;
        
        // Finite difference parameters (DeepMind MJPC compatible)
        double fd_tolerance;              // FD epsilon (DeepMind: 1e-6)
        int fd_mode;                      // 0=forward, 1=centered (DeepMind: configurable)

        // Instability diagnostics (QACC)
        bool debug_qacc_enable;           // Enable runtime QACC debug logging
        double debug_qacc_threshold;      // Log when |qacc| exceeds threshold
        int debug_qacc_max_logs;          // Maximum number of debug lines to print
    } ilqr_settings;
};

// Main Config struct to hold everything
struct Config {
    std::string model_path;
    std::string urdf_path;
    std::string q_ref_path;
    std::string v_ref_path;
    std::string contact_schedule_path;
    std::string results_path;
    bool verbose;
    bool save_trajectories;
    bool enable_rerun;  // Enable Rerun visualization
    
    // End-effector body names (loaded from config.yaml)
    std::string left_foot_body_name;
    std::string right_foot_body_name;
    std::string pelvis_body_name;       // Body for Pelvis/Feet cost z-position (e.g. "pelvis")
    std::string torso_body_name;        // Floating-base body for Walk forward direction (e.g. "torso")
    std::string waist_lower_body_name;  // Body for Walk com_vel: 0.5*(subtreeLinVel+torso_vel)
    
    MpcParams mpc;

    // Realism tests: separate plant simulation (YAML `plant:`, all defaults = plain run)
    PlantSettings plant;
    
    // Pre-built cost matrices (constructed after loading robot dimensions)
    Eigen::MatrixXd Q;
    Eigen::MatrixXd R;
    Eigen::MatrixXd Qf;
    
    // Norm parameters for each cost term
    std::map<std::string, ilqr::NormParams> norm_params;
    
    // Build cost matrices based on robot dimensions
    void buildCostMatrices(int nx, int nu, int nq);
};

// Function declaration for loading the config
Config loadConfigFromFile(const std::string& filepath);