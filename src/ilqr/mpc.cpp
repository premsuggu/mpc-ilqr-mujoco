// src/mpc.cpp
#include "ilqr/mpc.hpp"
#include <iostream>
#include <chrono>

#ifdef ENABLE_PROFILING
#include <map>
#include <vector>
struct ProfileData {
    std::vector<double> times;
};
extern std::map<std::string, ProfileData> prof_data;
#endif

// Constructor
MPC::MPC(RobotUtils& robot, int N, double dt, const std::string& urdf_path) 
        : robot_(robot), ilqr_(robot, N, dt, urdf_path), N_(N), dt_(dt), 
            t_idx_(0), has_prev_solution_(false),
            last_solve_cost_(0.0), last_solve_time_ms_(0.0) {
    // Set up reference windows and previous solution storage
    x_ref_window_.resize(N_ + 1);
    u_ref_window_.resize(N_);
    prev_xbar_.resize(N_ + 1);
    prev_ubar_.resize(N_);
    prev_K_.resize(N_);
    int nx = robot_.nx();
    int nu = robot_.nu();
    for (int i = 0; i <= N_; ++i) {
        x_ref_window_[i] = Eigen::VectorXd::Zero(nx);
        prev_xbar_[i] = Eigen::VectorXd::Zero(nx);
    }
    for (int i = 0; i < N_; ++i) {
        u_ref_window_[i] = Eigen::VectorXd::Zero(nu);
        prev_ubar_[i] = Eigen::VectorXd::Zero(nu);
        prev_K_[i] = Eigen::MatrixXd::Zero(nu, nx);
    }
    std::cout << "MPC initialized with N=" << N_ << ", dt=" << dt_ << std::endl;
}

bool MPC::stepOnce(const Eigen::VectorXd& x_measured, Eigen::VectorXd& u_apply) {
    auto start_time = std::chrono::steady_clock::now();
    try {
        // Grab the right reference window for this step
#ifdef ENABLE_PROFILING
        auto t_extract_start = std::chrono::steady_clock::now();
#endif
        extractReferenceWindow();
        // Contact schedule is indexed directly (not pre-windowed like x_ref/u_ref/height_ref
        // above) -- iLQR needs to know the current absolute step to offset it correctly. See
        // iLQR::setGlobalTimeOffset()'s doc comment and docs/work-log.md Phase 22.
        ilqr_.setGlobalTimeOffset(t_idx_);
#ifdef ENABLE_PROFILING
        auto t_extract_end = std::chrono::steady_clock::now();
        prof_data["MPC_extractReference"].times.push_back(
            std::chrono::duration<double, std::milli>(t_extract_end - t_extract_start).count());
#endif
        
        // Warm start iLQR if we have a previous solution
#ifdef ENABLE_PROFILING
        auto t_warm_start = std::chrono::steady_clock::now();
#endif
        // Plan/measurement mismatch: 0 in a perfect-model run (the measured state is the previous
        // plan's prediction); the realism tests (Phase 35, Phase D/E) make it nonzero.
        last_mismatch_ = (has_prev_solution_ && prev_xbar_.size() > 1)
                             ? (x_measured - prev_xbar_[1]).norm() : 0.0;
        if (has_prev_solution_) {
            ilqr_.initializeWithReference(x_measured, x_ref_window_, u_ref_window_, height_ref_window_, &prev_xbar_, &prev_ubar_);
        } else {
            ilqr_.initializeWithReference(x_measured, x_ref_window_, u_ref_window_, height_ref_window_);
        }
#ifdef ENABLE_PROFILING
        auto t_warm_end = std::chrono::steady_clock::now();
        prof_data["MPC_warmStart"].times.push_back(
            std::chrono::duration<double, std::milli>(t_warm_end - t_warm_start).count());
#endif
        
        // Run iLQR
        double solve_cost;
        bool success;
#ifdef ENABLE_PROFILING
        auto t_solve_start = std::chrono::steady_clock::now();
#endif
        success = ilqr_.solve(x_measured, x_ref_window_, u_ref_window_, height_ref_window_, solve_cost);
#ifdef ENABLE_PROFILING
        auto t_solve_end = std::chrono::steady_clock::now();
        prof_data["MPC_iLQR_solve"].times.push_back(
            std::chrono::duration<double, std::milli>(t_solve_end - t_solve_start).count());
#endif
        
        if (!success) {
            std::cerr << "iLQR solve failed at time index " << t_idx_ << std::endl;
            // If iLQR fails, use previous control or zero
            if (has_prev_solution_) {
                u_apply = prev_ubar_[0];
            } else {
                u_apply = Eigen::VectorXd::Zero(robot_.nu());
            }
            // The simulation still advances one step on failure (the caller applies a fallback
            // control and steps physics), so the reference/contact-schedule clock must advance
            // too -- otherwise every failed step permanently desyncs the reference window from
            // sim time (same bug class as docs/work-log.md Phase 22). See Phase 30.
            t_idx_++;
            return false;
        }
        
        // Compute TV-LQR control law
#ifdef ENABLE_PROFILING
        auto t_control_start = std::chrono::steady_clock::now();
#endif
        const auto& xbar = ilqr_.xbar();
        const auto& ubar = ilqr_.ubar();
        const auto& K = ilqr_.gainsK();
        Eigen::VectorXd x_err = x_measured - xbar[0];
        u_apply = ubar[0] + K[0] * x_err;
#ifdef ENABLE_PROFILING
        auto t_control_end = std::chrono::steady_clock::now();
        prof_data["MPC_computeControl"].times.push_back(
            std::chrono::duration<double, std::milli>(t_control_end - t_control_start).count());
#endif
        
        // Save solution for next time
        prev_xbar_ = xbar;
        prev_ubar_ = ubar;
        prev_K_ = K;
        has_prev_solution_ = true;
        last_solve_cost_ = solve_cost;
        auto end_time = std::chrono::steady_clock::now();
        auto duration = std::chrono::duration_cast<std::chrono::microseconds>(end_time - start_time);
        last_solve_time_ms_ = duration.count() / 1000.0;
        t_idx_++;
        // Log what happened
        logCurrentStep(x_measured, u_apply);
        logAppliedOptimal(x_measured, u_apply);
        return true;
    } catch (const std::exception& e) {
        std::cerr << "Exception in MPC step: " << e.what() << std::endl;
        u_apply = Eigen::VectorXd::Zero(robot_.nu());
        t_idx_++;  // sim still advances; keep the reference clock in sync (see failure path above)
        return false;
    }
}


void MPC::reset() {
    t_idx_ = 0;
    has_prev_solution_ = false;
    last_solve_cost_ = 0.0;
    last_solve_time_ms_ = 0.0;
    
    // Clear previous solution
    int nx = robot_.nx();
    int nu = robot_.nu();
    
    for (int i = 0; i <= N_; ++i) {
        prev_xbar_[i] = Eigen::VectorXd::Zero(nx);
    }
    for (int i = 0; i < N_; ++i) {
        prev_ubar_[i] = Eigen::VectorXd::Zero(nu);
        prev_K_[i] = Eigen::MatrixXd::Zero(nu, nx);
    }
    
    std::cout << "MPC reset" << std::endl;
}

void MPC::getNominalTrajectory(std::vector<Eigen::VectorXd>& x_traj,
                               std::vector<Eigen::VectorXd>& u_traj) const {
    if (has_prev_solution_) {
        x_traj = prev_xbar_;
        u_traj = prev_ubar_;
    } else {
        // Return empty trajectories if no solution available
        x_traj.clear();
        u_traj.clear();
    }
}

void MPC::extractReferenceWindow() {
    // Get reference window starting from current time index
    robot_.getReferenceWindow(t_idx_, N_, x_ref_window_, u_ref_window_, height_ref_window_);
}

Eigen::VectorXd MPC::computeTVLQRControl(const Eigen::VectorXd& x_measured) {
    // This method provides TV-LQR control between MPC solves  (Can be called at higher frequency than stepOnce)
    
    if (!has_prev_solution_) {
        return Eigen::VectorXd::Zero(robot_.nu());
    }
    
    // Use first gains and nominal from previous solution
    Eigen::VectorXd x_err = x_measured - prev_xbar_[0];
    // return prev_ubar_ + prev_K_ * x_err;
    return prev_ubar_[0] + prev_K_[0] * x_err;
}

void MPC::enableCSVLogging(const std::string& filename) {
    csv_filename_ = filename;
    csv_file_.open(csv_filename_, std::ios::out | std::ios::trunc);
    
    if (!csv_file_.is_open()) {
        std::cerr << "Failed to open CSV file: " << csv_filename_ << std::endl;
        return;
    }
    
    // Write CSV header
    csv_file_ << "time_index,time_sec,solve_cost,solve_time_ms";
    
    // Add state columns
    for (int i = 0; i < robot_.nx(); ++i) {
        csv_file_ << ",x_" << i;
    }
    
    // Add control columns
    for (int i = 0; i < robot_.nu(); ++i) {
        csv_file_ << ",u_" << i;
    }
    
    // Add reference state columns
    for (int i = 0; i < robot_.nx(); ++i) {
        csv_file_ << ",x_ref_" << i;
    }
    
    // Add reference control columns
    for (int i = 0; i < robot_.nu(); ++i) {
        csv_file_ << ",u_ref_" << i;
    }
    
    csv_file_ << std::endl;
    
    std::cout << "CSV logging started: " << csv_filename_ << std::endl;
}

void MPC::logCurrentStep(const Eigen::VectorXd& x_measured, const Eigen::VectorXd& u_applied) {
    if (!csv_file_.is_open()) {
        return;
    }
    
    // Basic info
    csv_file_ << t_idx_ << "," << (t_idx_ * dt_) << "," 
              << last_solve_cost_ << "," << last_solve_time_ms_;
    
    // Measured state
    for (int i = 0; i < x_measured.size(); ++i) {
        csv_file_ << "," << x_measured(i);
    }
    
    // Applied control
    for (int i = 0; i < u_applied.size(); ++i) {
        csv_file_ << "," << u_applied(i);
    }
    
    // Reference state (first element of current window)
    if (!x_ref_window_.empty()) {
        for (int i = 0; i < x_ref_window_[0].size(); ++i) {
            csv_file_ << "," << x_ref_window_[0](i);
        }
    } else {
        for (int i = 0; i < robot_.nx(); ++i) {
            csv_file_ << ",0.0";
        }
    }
    
    // Reference control (first element of current window)
    if (!u_ref_window_.empty()) {
        for (int i = 0; i < u_ref_window_[0].size(); ++i) {
            csv_file_ << "," << u_ref_window_[0](i);
        }
    } else {
        for (int i = 0; i < robot_.nu(); ++i) {
            csv_file_ << ",0.0";
        }
    }
    
    csv_file_ << std::endl;
}

void MPC::finalizeCSVLog() {
    if (csv_file_.is_open()) {
        csv_file_.flush();
        csv_file_.close();
        std::cout << "CSV log finalized: " << csv_filename_ << std::endl;
    }
}

void MPC::enableOptimalTrajectoryLogging(const std::string& base_path) {
    trajectory_base_path_ = base_path;
    
    // Open q_optimal.csv file
    std::string q_filename = base_path + "/q_optimal.csv";
    q_optimal_file_.open(q_filename, std::ios::out | std::ios::trunc);
    
    // Open u_optimal.csv file  
    std::string u_filename = base_path + "/u_optimal.csv";
    u_optimal_file_.open(u_filename, std::ios::out | std::ios::trunc);
    
    if (!q_optimal_file_.is_open() || !u_optimal_file_.is_open()) {
        std::cerr << "Failed to open optimal trajectory files in: " << base_path << std::endl;
        return;
    }
    
    // Write headers for q_optimal.csv (only position coordinates)
    q_optimal_file_ << "step,time_sec";
    for (int i = 0; i < robot_.nq(); ++i) {  // Only nq, not nx
        q_optimal_file_ << ",q_" << i;
    }
    q_optimal_file_ << std::endl;
    
    // Write headers for u_optimal.csv
    u_optimal_file_ << "step,time_sec";
    for (int i = 0; i < robot_.nu(); ++i) {
        u_optimal_file_ << ",u_" << i;
    }
    u_optimal_file_ << std::endl;

    // Open cost_breakdown.csv alongside the trajectory logs (per-cost-term diagnostics)
    std::string cost_filename = base_path + "/cost_breakdown.csv";
    cost_breakdown_file_.open(cost_filename, std::ios::out | std::ios::trunc);
    if (cost_breakdown_file_.is_open()) {
        cost_breakdown_file_ << "step,time_sec,total_cost,"
                              << "posture,control,joint_vel,height,velocity,upright,balance,pelvis_feet,walk,foot_anchor,gait"
                              << std::endl;
    } else {
        std::cerr << "Failed to open cost breakdown file: " << cost_filename << std::endl;
    }
    // Per-solve solver diagnostics (Phase 35, Phase E)
    solver_stats_file_.open(base_path + "/solver_stats.csv", std::ios::out | std::ios::trunc);
    if (solver_stats_file_.is_open()) {
        solver_stats_file_ << "step,time_sec,mismatch,iterations,accepted,alpha_min,cost_warm,cost_final,lambda,warm_closed_loop,placement_dx,placement_dy"
                           << std::endl;
    }
    // Same terms summed over the whole planned horizon (+ terminal); columns add up to total_cost
    std::string horizon_filename = base_path + "/cost_breakdown_horizon.csv";
    horizon_breakdown_file_.open(horizon_filename, std::ios::out | std::ios::trunc);
    if (horizon_breakdown_file_.is_open()) {
        horizon_breakdown_file_ << "step,time_sec,total_cost,"
                                << "posture,control,joint_vel,height,velocity,upright,balance,pelvis_feet,walk,foot_anchor,gait,terminal"
                                << std::endl;
    } else {
        std::cerr << "Failed to open horizon cost breakdown file: " << horizon_filename << std::endl;
    }

    // std::cout << "Optimal trajectory logging enabled. Files: " << q_filename << " and " << u_filename << std::endl;
}

void MPC::logAppliedOptimal(const Eigen::VectorXd& x_applied, const Eigen::VectorXd& u_applied) {
    if (!q_optimal_file_.is_open() || !u_optimal_file_.is_open()) {
        return;
    }
    
    // Log the applied state (x_applied is the current state, not the optimal)
    // We want the first element of the optimal trajectory from iLQR
    const auto& x_optimal = ilqr_.xbar();  // Get optimal state trajectory
    const auto& u_optimal = ilqr_.ubar();  // Get optimal control trajectory
    
    // Write applied optimal state (only q part - position coordinates)
    q_optimal_file_ << t_idx_ << "," << (t_idx_ * dt_);
    if (!x_optimal.empty()) {
        // Extract only q part (first nq elements) from state vector x = [q, v]
        int nq = robot_.nq();
        for (int i = 0; i < nq; ++i) {
            q_optimal_file_ << "," << x_optimal[0](i);
        }
    } else {
        // Fallback to current state q part if no optimal trajectory available
        int nq = robot_.nq();
        for (int i = 0; i < nq; ++i) {
            q_optimal_file_ << "," << x_applied(i);
        }
    }
    q_optimal_file_ << std::endl;
    
    // Write applied optimal control (first element of optimized trajectory)
    u_optimal_file_ << t_idx_ << "," << (t_idx_ * dt_);
    if (!u_optimal.empty()) {
        for (int i = 0; i < u_optimal[0].size(); ++i) {
            u_optimal_file_ << "," << u_optimal[0](i);
        }
    } else {
        // Fallback to applied control if no optimal trajectory available
        for (int i = 0; i < u_applied.size(); ++i) {
            u_optimal_file_ << "," << u_applied(i);
        }
    }
    u_optimal_file_ << std::endl;

    // Write per-term cost breakdown for this applied step (see iLQR::costBreakdown())
    if (cost_breakdown_file_.is_open()) {
        static const char* kTerms[] = {"posture", "control", "joint_vel", "height", "velocity",
                                       "upright", "balance", "pelvis_feet", "walk", "foot_anchor", "gait"};
        const auto& breakdown = ilqr_.costBreakdown();
        cost_breakdown_file_ << t_idx_ << "," << (t_idx_ * dt_) << "," << last_solve_cost_;
        for (const char* term : kTerms) {
            auto it = breakdown.find(term);
            cost_breakdown_file_ << "," << (it != breakdown.end() ? it->second : 0.0);
        }
        cost_breakdown_file_ << std::endl;
    }
    if (solver_stats_file_.is_open()) {
        const auto& st = ilqr_.lastSolveStats();
        solver_stats_file_ << t_idx_ << "," << (t_idx_ * dt_) << "," << last_mismatch_ << ","
                           << st.iterations << "," << st.accepted << "," << st.alpha_min << ","
                           << st.cost_warm << "," << st.cost_final << "," << st.lambda_final << ","
                           << st.warm_closed_loop << "," << ilqr_.placementOffset().x() << ","
                           << ilqr_.placementOffset().y() << std::endl;
    }
    if (horizon_breakdown_file_.is_open()) {
        static const char* kHTerms[] = {"posture", "control", "joint_vel", "height", "velocity", "upright",
                                        "balance", "pelvis_feet", "walk", "foot_anchor", "gait", "terminal"};
        const auto& hb = ilqr_.horizonCostBreakdown();
        horizon_breakdown_file_ << t_idx_ << "," << (t_idx_ * dt_) << "," << last_solve_cost_;
        for (const char* term : kHTerms) {
            auto it = hb.find(term);
            horizon_breakdown_file_ << "," << (it != hb.end() ? it->second : 0.0);
        }
        horizon_breakdown_file_ << std::endl;
    }
}

void MPC::finalizeOptimalTrajectoryLog() {
    if (q_optimal_file_.is_open()) {
        q_optimal_file_.flush();
        q_optimal_file_.close();
    }
    if (u_optimal_file_.is_open()) {
        u_optimal_file_.flush();
        u_optimal_file_.close();
    }
    if (cost_breakdown_file_.is_open()) {
        cost_breakdown_file_.flush();
        cost_breakdown_file_.close();
    }
    if (horizon_breakdown_file_.is_open()) {
        horizon_breakdown_file_.flush();
        horizon_breakdown_file_.close();
    }
    if (solver_stats_file_.is_open()) {
        solver_stats_file_.flush();
        solver_stats_file_.close();
    }
    std::cout << "Optimal trajectory logs finalized: " << trajectory_base_path_
              << "/q_optimal.csv, u_optimal.csv, and cost_breakdown.csv" << std::endl;
}

void MPC::configureNorms(const std::map<std::string, ilqr::NormParams>& norm_params) {
    ilqr_.setNormParams(norm_params);
}

void MPC::configureSolver(double reg_min, double reg_max, double reg_increase_factor,
                         double reg_decrease_factor, double trust_region_good,
                         double trust_region_poor, int num_line_search_steps,
                         double min_linesearch_step, double line_search_tolerance,
                         double quu_regularization, double convergence_threshold) {
    ilqr_.configureSolver(reg_min, reg_max, reg_increase_factor, reg_decrease_factor,
                         trust_region_good, trust_region_poor, num_line_search_steps,
                         min_linesearch_step, line_search_tolerance,
                         quu_regularization, convergence_threshold);
}