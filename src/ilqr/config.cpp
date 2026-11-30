#include "ilqr/config.hpp"
#include <iostream>
#include <stdexcept>

Config loadConfigFromFile(const std::string& filepath) {
    Config config;
    try {
        YAML::Node yaml_node = YAML::LoadFile(filepath);

        // Load top-level and robot parameters
        config.model_path = yaml_node["robot"]["model_path"].as<std::string>();
        config.urdf_path = yaml_node["robot"]["urdf_path"].as<std::string>();
        
        // Load end-effector body names
        if (!yaml_node["robot"]["ee_feet"]) {
            std::cerr << "ERROR: config.yaml missing 'robot.ee_feet' section!" << std::endl;
            std::cerr << "Required format:" << std::endl;
            std::cerr << "  ee_feet:" << std::endl;
            std::cerr << "    left_feet_ee: \"foot_left\"" << std::endl;
            std::cerr << "    right_feet_ee: \"foot_right\"" << std::endl;
            exit(1);
        }
        auto ee_feet_node = yaml_node["robot"]["ee_feet"];
        config.left_foot_body_name = ee_feet_node["left_feet_ee"].as<std::string>();
        config.right_foot_body_name = ee_feet_node["right_feet_ee"].as<std::string>();
        // Pelvis body name for Pelvis/Feet cost
        if (yaml_node["robot"]["pelvis_body_name"]) {
            config.pelvis_body_name = yaml_node["robot"]["pelvis_body_name"].as<std::string>();
        } else {
            config.pelvis_body_name = "pelvis";
        }
        if (yaml_node["robot"]["torso_body_name"]) {
            config.torso_body_name = yaml_node["robot"]["torso_body_name"].as<std::string>();
        } else {
            config.torso_body_name = "torso";   // Default for DM humanoid
        }
        if (yaml_node["robot"]["waist_lower_body_name"]) {
            config.waist_lower_body_name = yaml_node["robot"]["waist_lower_body_name"].as<std::string>();
        } else {
            config.waist_lower_body_name = "waist_lower";  // Default for DM humanoid
        }
        
        config.q_ref_path = yaml_node["reference_trajectory"]["q_ref"].as<std::string>();
        config.v_ref_path = yaml_node["reference_trajectory"]["v_ref"].as<std::string>();
        config.contact_schedule_path = yaml_node["reference_trajectory"]["contact_schedule"].as<std::string>();
        config.results_path = yaml_node["logging"]["results_path"].as<std::string>();
        config.verbose = yaml_node["logging"]["verbose"].as<bool>();
        config.save_trajectories = yaml_node["logging"]["save_trajectories"].as<bool>();
        
        // Realism tests (docs/work-log.md Phase 35, Phase D): optional `plant:` section
        if (yaml_node["plant"]) {
            const YAML::Node p = yaml_node["plant"];
            PlantSettings& ps = config.plant;
            ps.enabled = p["enabled"].as<bool>(false);
            ps.mass_scale = p["mass_scale"].as<double>(1.0);
            ps.friction_scale = p["friction_scale"].as<double>(1.0);
            ps.qpos_noise_std = p["qpos_noise_std"].as<double>(0.0);
            ps.qvel_noise_std = p["qvel_noise_std"].as<double>(0.0);
            ps.qpos_joint_noise_std = p["qpos_joint_noise_std"].as<double>(-1.0);
            ps.control_delay_steps = p["control_delay_steps"].as<int>(0);
            ps.seed = p["seed"].as<unsigned>(1);
            if (ps.mass_scale <= 0.0 || ps.friction_scale <= 0.0 || ps.qpos_noise_std < 0.0 ||
                ps.qvel_noise_std < 0.0 || ps.control_delay_steps < 0) {
                throw std::runtime_error("plant: scales must be > 0, noise and delay >= 0");
            }
            if (p["pushes"]) {
                for (const auto& n : p["pushes"]) {
                    PlantPush push;
                    push.t_start = n["t_start"].as<double>();
                    push.duration = n["duration"].as<double>();
                    push.body = n["body"].as<std::string>();
                    const auto f = n["force"].as<std::vector<double>>();
                    if (f.size() != 3) throw std::runtime_error("plant push: force needs 3 values");
                    push.force = Eigen::Vector3d(f[0], f[1], f[2]);
                    ps.pushes.push_back(push);
                }
            }
        }

        // Load visualization parameters
        config.enable_rerun = yaml_node["visualization"]["enable_rerun"].as<bool>(false);  // Default to false

        // Load MPC parameters
        auto mpc_node = yaml_node["mpc"];
        config.mpc.horizon = mpc_node["horizon"].as<int>();
        config.mpc.dt = mpc_node["dt"].as<double>();
        config.mpc.physics_dt = mpc_node["physics_dt"].as<double>();
        config.mpc.gravity = mpc_node["gravity"].as<std::vector<double>>();
        config.mpc.sim_steps = mpc_node["sim_steps"].as<int>();
        config.mpc.contact_impratio = mpc_node["contact_impratio"].as<double>();
        config.mpc.delay_compensation_steps = mpc_node["delay_compensation_steps"].as<int>(0);
        if (config.mpc.delay_compensation_steps < 0) {
            throw std::runtime_error("mpc.delay_compensation_steps must be >= 0");
        }
        config.mpc.control_reference = mpc_node["control_reference"].as<std::string>("zero");
        if (config.mpc.control_reference != "zero" && config.mpc.control_reference != "joint_position") {
            throw std::runtime_error("mpc.control_reference must be \"zero\" or \"joint_position\"");
        }

        // Load cost weights
        auto costs_node = mpc_node["cost_weights"];

        // Posture cost (joint angles [7:nq], Quadratic norm)
        config.mpc.costs.W_posture          = costs_node["posture"]["weight"].as<double>();
        config.mpc.costs.W_posture_terminal = costs_node["posture"]["terminal_weight"].as<double>();
        config.mpc.costs.W_position         = costs_node["posture"]["position_weight"].as<double>(0.0);

        // Control regularization
        config.mpc.costs.R_control = costs_node["control"]["R_control"].as<double>();

        // Task-specific weights
        config.mpc.costs.W_height   = costs_node["W_height"].as<double>();
        config.mpc.costs.W_vel      = costs_node["W_vel"].as<double>();
        config.mpc.costs.W_joint_vel = costs_node["W_joint_vel"].as<double>();
        config.mpc.costs.W_upright     = costs_node["W_upright"].as<double>();
        config.mpc.costs.w_balance     = costs_node["w_balance"].as<double>();
        config.mpc.costs.balance_time_constant = costs_node["balance_time_constant"].as<double>(0.3);  // Default 0.3s (walk)
        config.mpc.costs.balance_foot_offset_x = 0.0;
        config.mpc.costs.balance_foot_offset_y = 0.0;
        if (costs_node["balance_foot_offset"]) {
            const YAML::Node& off = costs_node["balance_foot_offset"];
            if (!off.IsSequence() || off.size() != 2) {
                throw YAML::Exception(off.Mark(), "balance_foot_offset must be a 2-element list [x, y]");
            }
            config.mpc.costs.balance_foot_offset_x = off[0].as<double>();
            config.mpc.costs.balance_foot_offset_y = off[1].as<double>();
        }
        config.mpc.costs.balance_target = costs_node["balance_target"].as<std::string>("segment");
        if (config.mpc.costs.balance_target != "segment" && config.mpc.costs.balance_target != "reference") {
            throw std::runtime_error("cost_weights.balance_target must be \"segment\" or \"reference\"");
        }
        config.mpc.costs.W_pelvis_feet = costs_node["W_pelvis_feet"].as<double>(1.0);
        config.mpc.costs.W_foot_anchor = costs_node["W_foot_anchor"].as<double>(0.0);
        config.mpc.costs.W_gait = costs_node["W_gait"].as<double>(0.0);
        config.mpc.costs.gait_step_height = costs_node["gait_step_height"].as<double>(0.05);
        config.mpc.costs.W_gait_xy = costs_node["W_gait_xy"].as<double>(0.0);
        config.mpc.costs.foot_placement_gain = costs_node["foot_placement_gain"].as<double>(0.0);
        config.mpc.costs.foot_placement_max = costs_node["foot_placement_max"].as<double>(0.15);
        config.mpc.costs.foot_placement_gain_x = costs_node["foot_placement_gain_x"].as<double>(0.0);
        config.mpc.costs.foot_placement_mode = costs_node["foot_placement_mode"].as<std::string>("capture_point");
        if (config.mpc.costs.foot_placement_mode != "capture_point" && config.mpc.costs.foot_placement_mode != "velocity") {
            throw std::runtime_error("cost_weights.foot_placement_mode must be \"capture_point\" or \"velocity\"");
        }
        config.mpc.costs.balance_support = costs_node["balance_support"].as<std::string>("stance");
        if (config.mpc.costs.balance_support != "stance" && config.mpc.costs.balance_support != "all_feet") {
            throw std::runtime_error("cost_weights.balance_support must be \"stance\" or \"all_feet\"");
        }
        config.mpc.costs.W_walk        = costs_node["W_walk"].as<double>(1.0);
        config.mpc.costs.speed_goal    = costs_node["speed_goal"].as<double>(0.0);
        
        // // Load constraints       -        UPDATE: Removed soft constraints
        // auto constraints_node = mpc_node["constraints"];
        // config.mpc.joint_limit_weight = constraints_node["joint_limit_weight"].as<double>();
        // config.mpc.torque_limit_weight = constraints_node["torque_limit_weight"].as<double>();
        
        // Load iLQR solver settings
        if (mpc_node["ilqr_settings"]) {
            auto solver_node = mpc_node["ilqr_settings"];
            config.mpc.ilqr_settings.initial_regularization = solver_node["initial_regularization"].as<double>();
            config.mpc.ilqr_settings.reset_regularization = solver_node["reset_regularization"].as<bool>(true);
            config.mpc.ilqr_settings.num_threads = solver_node["num_threads"].as<int>(0);
            config.mpc.ilqr_settings.warm_start_feedback = solver_node["warm_start_feedback"].as<bool>(false);
            config.mpc.ilqr_settings.max_iterations = solver_node["max_iterations"].as<int>();
            config.mpc.ilqr_settings.tolerance = solver_node["tolerance"].as<double>();
            config.mpc.ilqr_settings.reg_min = solver_node["reg_min"].as<double>();
            config.mpc.ilqr_settings.reg_max = solver_node["reg_max"].as<double>();
            config.mpc.ilqr_settings.reg_increase_factor = solver_node["reg_increase_factor"].as<double>();
            config.mpc.ilqr_settings.reg_decrease_factor = solver_node["reg_decrease_factor"].as<double>();
            config.mpc.ilqr_settings.trust_region_good = solver_node["trust_region_good"].as<double>();
            config.mpc.ilqr_settings.trust_region_poor = solver_node["trust_region_poor"].as<double>();
            config.mpc.ilqr_settings.num_line_search_steps = solver_node["num_line_search_steps"].as<int>();
            config.mpc.ilqr_settings.min_linesearch_step = solver_node["min_linesearch_step"].as<double>();
            config.mpc.ilqr_settings.line_search_tolerance = solver_node["line_search_tolerance"].as<double>();
            config.mpc.ilqr_settings.quu_regularization = solver_node["quu_regularization"].as<double>();
            config.mpc.ilqr_settings.convergence_threshold = solver_node["convergence_threshold"].as<double>();
            config.mpc.ilqr_settings.fd_tolerance = solver_node["fd_tolerance"].as<double>();
            config.mpc.ilqr_settings.fd_mode = solver_node["fd_mode"].as<int>();
            config.mpc.ilqr_settings.debug_qacc_enable = solver_node["debug_qacc_enable"].as<bool>(false);
            config.mpc.ilqr_settings.debug_qacc_threshold = solver_node["debug_qacc_threshold"].as<double>(1e4);
            config.mpc.ilqr_settings.debug_qacc_max_logs = solver_node["debug_qacc_max_logs"].as<int>(20);
        } else {
            // Default values if not specified
            config.mpc.ilqr_settings.initial_regularization = 1e-6;
            config.mpc.ilqr_settings.max_iterations = 10;
            config.mpc.ilqr_settings.tolerance = 1e-4;
            config.mpc.ilqr_settings.reg_min = 1e-6;
            config.mpc.ilqr_settings.reg_max = 100.0;
            config.mpc.ilqr_settings.reg_increase_factor = 10.0;
            config.mpc.ilqr_settings.reg_decrease_factor = 10.0;
            config.mpc.ilqr_settings.trust_region_good = 0.75;
            config.mpc.ilqr_settings.trust_region_poor = 0.25;
            config.mpc.ilqr_settings.num_line_search_steps = 10;
            config.mpc.ilqr_settings.min_linesearch_step = 1e-3;
            config.mpc.ilqr_settings.line_search_tolerance = 1e-6;
            config.mpc.ilqr_settings.quu_regularization = 1e-4;
            config.mpc.ilqr_settings.convergence_threshold = 1e-8;
            config.mpc.ilqr_settings.fd_tolerance = 1e-6;
            config.mpc.ilqr_settings.fd_mode = 0;
            config.mpc.ilqr_settings.debug_qacc_enable = false;
            config.mpc.ilqr_settings.debug_qacc_threshold = 1e4;
            config.mpc.ilqr_settings.debug_qacc_max_logs = 20;
        }
        
        // Load norm types for cost terms
        if (mpc_node["norm_types"]) {
            const YAML::Node& norm_types = mpc_node["norm_types"];
            
            for (YAML::const_iterator it = norm_types.begin(); it != norm_types.end(); ++it) {
                std::string cost_name = it->first.as<std::string>();
                int type = it->second["type"].as<int>();
                double p = it->second["p"].as<double>();
                double q = it->second["q"].as<double>();
                
                config.norm_params[cost_name] = ilqr::NormParams{
                    static_cast<ilqr::NormType>(type), p, q
                };
            }
        }

    } catch (const YAML::Exception& e) {
        std::cerr << "Failed to load or parse config.yaml: " << e.what() << std::endl;
        exit(1);
    }
    return config;
}

void Config::buildCostMatrices(int nx, int nu, int nq) {
    // --- Q: posture cost ---
    // Only joint angles qpos[7:nq] are penalised (DeepMind "Posture", Quadratic).
    // Base orientation (indices 3-6: quaternion) and all velocity rows stay zero -- upright/
    // balance/height already cover orientation and height, and tracking absolute orientation
    // via posture would double-count with those. Base XY position (indices 0-1) is zero by
    // default too (same DeepMind convention), but can optionally be given a small weight via
    // `posture.position_weight` in the config -- see docs/work-log.md Phase 26: with it at 0
    // (every config before this session), nothing in the cost function gives the controller any
    // incentive to track the reference's forward progress, only its joint-angle swing pattern.
    Q = Eigen::MatrixXd::Zero(nx, nx);
    if (mpc.costs.W_position > 0.0) {
        Q(0, 0) = mpc.costs.W_position;
        Q(1, 1) = mpc.costs.W_position;
    }
    for (int i = 7; i < nq; ++i)
        Q(i, i) = mpc.costs.W_posture;

    // --- R: control regularization (uniform across all actuators) ---
    R = Eigen::MatrixXd::Identity(nu, nu) * mpc.costs.R_control;

    // --- Qf: terminal posture cost (same structure, independent weight) ---
    Qf = Eigen::MatrixXd::Zero(nx, nx);
    if (mpc.costs.W_position > 0.0) {
        Qf(0, 0) = mpc.costs.W_position;
        Qf(1, 1) = mpc.costs.W_position;
    }
    for (int i = 7; i < nq; ++i)
        Qf(i, i) = mpc.costs.W_posture_terminal;

    std::cout << "Cost matrices built: Q(" << nx << "x" << nx
              << "), R(" << nu << "x" << nu
              << "), Qf(" << nx << "x" << nx << ")" << std::endl;
}