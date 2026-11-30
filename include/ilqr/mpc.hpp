#pragma once

#include "ilqr/robot_utils.hpp"
#include "ilqr/ilqr.hpp"
#include "ilqr/norm.hpp"
#include <vector>
#include <fstream>
#include <string>
#include <map>

/**
 * @brief Model Predictive Control orchestrator
 * 
 * Manages the MPC loop:
 * - Maintains time index and reference windows
 * - Calls iLQR solver for single iterations
 * - Applies TV-LQR feedback between solves
 * - Handles warm starting and logging
 */
class MPC {
public:
    MPC(RobotUtils& robot, int N, double dt, const std::string& urdf_path);

    // Main MPC step (call at 50Hz)
    bool stepOnce(const Eigen::VectorXd& x_measured, Eigen::VectorXd& u_apply);

    // Configuration and state
    void reset();
    void setTimeIndex(int t_idx) { t_idx_ = t_idx; }
    int getTimeIndex() const { return t_idx_; }
    
    /**
     * @brief Set gravity magnitude for balance cost computation
     * @param g Gravity magnitude (m/s^2)
     */
    void setGravity(double g) { ilqr_.setGravity(g); }
    
    /**
     * @brief Set balance time constant (omega_0) for capture point computation
     * @param omega Balance time constant (s). DeepMind: 0.2s for stand, 0.3s for walk
     */
    void setBalanceTimeConstant(double omega) { ilqr_.setBalanceTimeConstant(omega); }
    
    /**
     * @brief Configure finite difference parameters (DeepMind MJPC compatible)
     * @param fd_tol Finite difference epsilon (default: 1e-6)
     * @param fd_mode 0=forward differences, 1=centered differences (default: 0)
     */
    void setBalanceFootOffset(const Eigen::Vector2d& offset) { ilqr_.setBalanceFootOffset(offset); }
    void setBalanceTargetReference(bool on) { ilqr_.setBalanceTargetReference(on); }
    void setBalanceAllFeet(bool on) { ilqr_.setBalanceAllFeet(on); }
    void setFootPlacement(double gain_x, double gain_y, double max_offset, bool velocity_mode) {
        ilqr_.setFootPlacement(gain_x, gain_y, max_offset, velocity_mode);
    }
    void setFiniteDiffParams(double fd_tol, int fd_mode) {
        ilqr_.setFiniteDiffParams(fd_tol, fd_mode);
    }

    /**
     * @brief iLQR iterations per solve() and relative-cost convergence tolerance
     *        (YAML ilqr_settings.max_iterations / tolerance). Until Phase 31 these YAML keys
     *        were parsed but never applied (the solver always used 10 / 1e-4).
     */
    void setMaxIterations(int max_iter) { ilqr_.setMaxIterations(max_iter); }
    void setTolerance(double tol) { ilqr_.setTolerance(tol); }
    void setResetRegularization(bool reset) { ilqr_.setResetRegularization(reset); }
    void setNumThreads(int n) { ilqr_.setNumThreads(n); }
    void setWarmStartFeedback(bool on) { ilqr_.setWarmStartFeedback(on); }
    int numThreads() const { return ilqr_.numThreads(); }
    void setRegularization(double lambda) { ilqr_.setRegularization(lambda); }
    double getRegularization() const { return ilqr_.regularization(); }
    
    /**
     * @brief Configure norm parameters for all cost terms
     * @param norm_params Map of cost term names to their norm configurations
     */
    void configureNorms(const std::map<std::string, ilqr::NormParams>& norm_params);
    
    /**
     * @brief Configure iLQR solver settings
     */
    void configureSolver(double reg_min, double reg_max, double reg_increase_factor,
                        double reg_decrease_factor, double trust_region_good,
                        double trust_region_poor, int num_line_search_steps,
                        double min_linesearch_step, double line_search_tolerance,
                        double quu_regularization, double convergence_threshold);

    // CSV logging (now always enabled once initialized)
    void enableCSVLogging(const std::string& filename); // kept for filename selection
    void logCurrentStep(const Eigen::VectorXd& x_measured, const Eigen::VectorXd& u_applied);
    void finalizeCSVLog(); // optional explicit flush/close
    
    // Optimal trajectory logging
    void enableOptimalTrajectoryLogging(const std::string& base_path); // choose path
    void logAppliedOptimal(const Eigen::VectorXd& x_applied, const Eigen::VectorXd& u_applied);
    void finalizeOptimalTrajectoryLog();

    // Access to internal components
    const iLQR& solver() const { return ilqr_; }
    const std::vector<Eigen::MatrixXd>& gainsK() const { return prev_K_; }
    double getLastSolveCost() const { return last_solve_cost_; }
    const iLQR::SolveStats& getSolveStats() const { return ilqr_.lastSolveStats(); }
    double getLastMismatch() const { return last_mismatch_; }

    // Per-cost-term breakdown for the step just applied (see iLQR::costBreakdown() for keys)
    const std::map<std::string, double>& getCostBreakdown() const { return ilqr_.costBreakdown(); }
    // Same terms summed over the planned horizon (+ "terminal"); adds up to getLastSolveCost()
    const std::map<std::string, double>& getHorizonCostBreakdown() const { return ilqr_.horizonCostBreakdown(); }

    // Trajectory access for logging
    void getNominalTrajectory(std::vector<Eigen::VectorXd>& x_traj,
                              std::vector<Eigen::VectorXd>& u_traj) const;

private:
    RobotUtils& robot_;
    iLQR ilqr_;
    
    int N_;           // Horizon length  
    double dt_;       // Time step
    int t_idx_;       // Current time index into reference

    // Reference window (extracted each iteration)
    std::vector<Eigen::VectorXd> x_ref_window_, u_ref_window_;
    std::vector<Eigen::Vector3d> height_ref_window_;  // Height reference window

    // Previous solution for warm starting
    bool has_prev_solution_;
    std::vector<Eigen::VectorXd> prev_xbar_, prev_ubar_;
    std::vector<Eigen::MatrixXd> prev_K_;

    // Statistics
    double last_solve_cost_;
    double last_solve_time_ms_;

    // CSV logging
    std::ofstream csv_file_;
    std::string csv_filename_;
    
    // Optimal trajectory logging (always active once enabled)
    std::string trajectory_base_path_;
    std::ofstream q_optimal_file_;
    std::ofstream u_optimal_file_;
    std::ofstream solver_stats_file_;       // solver_stats.csv: per-solve diagnostics (Phase E)
    double last_mismatch_ = 0.0;            // |x_measured - previous plan's x[1]|
    std::ofstream horizon_breakdown_file_;  // cost_breakdown_horizon.csv: horizon-summed terms
    std::ofstream cost_breakdown_file_;  // per-term cost breakdown, opened/closed alongside the above

    // Helper functions
    void extractReferenceWindow();
    Eigen::VectorXd computeTVLQRControl(const Eigen::VectorXd& x_measured);
};