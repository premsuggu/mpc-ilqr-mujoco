#pragma once

#include "ilqr/robot_utils.hpp"
#include "ilqr/derivatives.hpp"
#include "ilqr/norm.hpp"
#include "ilqr/thread_pool.hpp"
#include <memory>
#include <vector>
#include <map>
#include <string>

/**
 * @brief Iterative LQR solver for MPC
 * 
 * Implements single-iteration iLQR with MuJoCo dynamics:
 * - Forward rollout with nominal controls
 * - Finite-difference linearization 
 * - Backward pass (Riccati recursion)
 * - Forward line search
 * - Output: nominal trajectories + TV-LQR gains
 */
class iLQR {
public:
    iLQR(RobotUtils& robot, int N, double dt, const std::string& urdf_path);

    // Configuration
    void setRegularization(double lambda);
    void setMaxIterations(int max_iter) { max_iterations_ = max_iter; }
    void setTolerance(double tol) { tolerance_ = tol; }
    // See Config::MPCConfig::ILQRSettings::reset_regularization (docs/work-log.md Phase 35)
    void setResetRegularization(bool reset) { reset_regularization_ = reset; }
    double regularization() const { return reg_lambda_; }

    // Worker threads for the per-node / per-candidate work of a solve (FD linearization, cost
    // derivatives, line-search candidates). 1 = the original single-threaded code path; n > 1
    // gives bit-identical results, only faster (docs/work-log.md Phase 35, Phase B).
    void setNumThreads(int n);

    // Per-solve diagnostics (docs/work-log.md Phase 35, Phase E): written to solver_stats.csv by MPC.
    struct SolveStats {
        int iterations = 0;          // iterations started
        int accepted = 0;            // line searches that accepted a step
        double alpha_min = 0.0;      // smallest accepted step size (0 if none accepted)
        double cost_warm = 0.0;      // cost of the warm start rolled out from x0 (iteration 0)
        double cost_final = 0.0;     // cost returned
        double lambda_final = 0.0;   // regularization at the end of the solve
        int warm_closed_loop = 0;    // 1 if the closed-loop warm start was used (warm_start_feedback)
    };
    // Closed-loop warm start (Phase E): roll the shifted previous plan out from the measured state
    // with the previous feedback gains, u = ubar + K (x - xbar), and use it if it is cheaper than
    // the open-loop rollout of ubar. Default off (= the original open-loop warm start).
    void setWarmStartFeedback(bool on) { warm_start_feedback_ = on; }
    const SolveStats& lastSolveStats() const { return stats_; }
    int numThreads() const { return pool_ ? pool_->size() : 1; }
    
    // Finite difference configuration (DeepMind MJPC compatible)
    void setFiniteDiffParams(double fd_tol, int fd_mode) {
        robot_.setFiniteDiffParams(fd_tol, fd_mode);
    }
    
    /**
     * @brief Set gravity magnitude for balance cost computation
     * @param g Gravity magnitude (m/s^2)
     */
    void setGravity(double g) { derivatives_.setGravity(g); }
    void setBalanceTimeConstant(double omega) { derivatives_.setBalanceTimeConstant(omega); }
    /// Support-anchor offset in each foot body's frame (x fwd, y left), see Config.
    void setBalanceFootOffset(const Eigen::Vector2d& offset) { balance_foot_offset_ = offset; }
    /// true: balance target = segment projection + the reference pose's CoM offset from its own
    /// stance-foot segment (see Config::balance_target). Default false (DeepMind segment target).
    void setBalanceTargetReference(bool on) { balance_target_reference_ = on; }
    /// true: balance target = midpoint of BOTH feet at every node (MJPC legged-gait "Balance"),
    /// instead of the stance-foot segment (see Config::balance_support). Default false.
    void setBalanceAllFeet(bool on) { balance_all_feet_ = on; }
    // Adaptive foot placement (Phase 35 E, method A): the swing-foot LANDING point moves by an
    // offset computed once per solve from x0, per axis gain * e, clamped to `max_offset` m:
    //   mode capture_point: e = CP(x0) - CP(reference at t0), CP = CoM_xy + v_base_xy * T
    //   mode velocity:      e = T * (v_base_xy - v_ref_xy)        (Raibert-style)
    // The swing path's xy target gets minjerk(s) * offset (0 at lift-off, 1 at touchdown), so the
    // foot is never asked to jump at lift-off. gain_y = lateral (default use), gain_x = forward.
    void setFootPlacement(double gain_x, double gain_y, double max_offset, bool velocity_mode) {
        foot_placement_gain_ = Eigen::Vector2d(gain_x, gain_y);
        foot_placement_max_ = max_offset;
        foot_placement_velocity_ = velocity_mode;
    }
    const Eigen::Vector2d& placementOffset() const { return placement_offset_; }
    /**
     * @brief Set the current absolute simulation step, for indexing the (unwindowed)
     * contact schedule from stance-gated cost terms (balance, etc).
     *
     * The horizon-local time index `t` used throughout this class's cost functions (0..N_-1/N_)
     * is NOT the same as the absolute simulation step: x_ref_/u_ref_/height_ref_ are pre-windowed
     * per MPC step (via RobotUtils::getReferenceWindow(t_idx_, N_, ...)) so index `t` already means
     * "t_idx_ + t" for those -- but RobotUtils::isStance(ee_idx, t) indexes directly into the full,
     * un-windowed contact schedule with whatever `t` it's given. Every call site must therefore add
     * this offset itself (t0_global_ + t) rather than passing the local `t` alone -- previously none
     * did, so every solve() queried contact_schedule_[0..N_-1] regardless of the actual simulation
     * time, i.e. stance detection was frozen at the start of the reference for the entire run after
     * the first few steps. See docs/work-log.md Phase 22. MPC::stepOnce() calls this once per step.
     */
    void setGlobalTimeOffset(int t0) { t0_global_ = t0; }
    /**
     * @brief Set norm parameters for all cost terms
     * @param norm_params Map of cost term names to their norm configurations
     */
    void setNormParams(const std::map<std::string, ilqr::NormParams>& norm_params);
    
    /**
     * @brief Configure iLQR solver settings
     */
    void configureSolver(double reg_min, double reg_max, double reg_increase_factor,
                        double reg_decrease_factor, double trust_region_good,
                        double trust_region_poor, int num_line_search_steps,
                        double min_linesearch_step, double line_search_tolerance,
                        double quu_regularization, double convergence_threshold);

    // solve (multi-iteration iLQR)
    bool solve(const Eigen::VectorXd& x0,
               const std::vector<Eigen::VectorXd>& x_ref,
               const std::vector<Eigen::VectorXd>& u_ref,
               const std::vector<Eigen::Vector3d>& height_ref,
               double& cost_out);

    // Access results
    const std::vector<Eigen::VectorXd>& xbar() const { return xbar_; }
    const std::vector<Eigen::VectorXd>& ubar() const { return ubar_; }
    const std::vector<Eigen::MatrixXd>& gainsK() const { return K_; }
    const std::vector<Eigen::VectorXd>& gainsKff() const { return kff_; }

    /**
     * @brief Per-cost-term scalar breakdown for the step actually applied (xbar_[0]/ubar_[0]),
     * recomputed at the end of every solve() call. Keys match the terms summed in
     * computeTotalCost() at t=0: "posture", "control", "joint_vel", "height", "velocity",
     * "upright", "balance", "pelvis_feet", "walk". A term is present only if its weight is > 0
     * that step. Note this is the t=0 node only, not the horizon sum that solve() reports.
     */
    const std::map<std::string, double>& costBreakdown() const { return cost_breakdown_; }

    /**
     * @brief Same terms summed over the running nodes 0..N-1 of the final nominal trajectory,
     * plus "terminal" (the node-N terms), so the values add up to computeTotalCost(xbar_, ...).
     * Recomputed at the end of every solve() call.
     */
    const std::map<std::string, double>& horizonCostBreakdown() const { return horizon_breakdown_; }

    // Reference-aware initialization for better cold start
    void initializeWithReference(const Eigen::VectorXd& x0,
                                const std::vector<Eigen::VectorXd>& x_ref,
                                const std::vector<Eigen::VectorXd>& u_ref,
                                const std::vector<Eigen::Vector3d>& height_ref,
                                const std::vector<Eigen::VectorXd>* prev_xbar = nullptr,
                                const std::vector<Eigen::VectorXd>* prev_ubar = nullptr);

private:
    // White-box unit tests (tests/ilqr/test_cost_gradient_consistency.cpp) inspect the assembled
    // cost gradient (lx_/lu_) against finite differences of computeTotalCost(); this keeps that
    // access out of the public API.
    friend class iLQRTestAccess;

    RobotUtils& robot_;
    derivatives::symDerivatives derivatives_;  // Symbolic derivatives system
    int N_;      // Horizon length
    double dt_;
    int t0_global_ = 0;  // Current absolute simulation step; see setGlobalTimeOffset() above

    // Regularization and options
    double reg_lambda_;
    int max_iterations_;
    double tolerance_;
    bool reset_regularization_ = true;
    std::unique_ptr<ilqr::ThreadPool> pool_;  // null = single-threaded
    SolveStats stats_;
    bool warm_start_feedback_ = false;
    Eigen::Vector2d foot_placement_gain_ = Eigen::Vector2d::Zero();
    double foot_placement_max_ = 0.15;
    bool foot_placement_velocity_ = false;
    Eigen::Vector2d placement_offset_ = Eigen::Vector2d::Zero();
    void updatePlacementOffset(const Eigen::VectorXd& x0);
    bool warm_pred_valid_ = false;     // previous plan's prediction for the new node 0 is known
    Eigen::VectorXd warm_pred0_;       // = previous xbar[1] (solve() overwrites xbar_[0] with x0)
    void warmStartClosedLoop(const Eigen::VectorXd& x0, const std::vector<Eigen::VectorXd>& x_ref,
                             const std::vector<Eigen::VectorXd>& u_ref);
    void parallelFor(int begin, int end, const std::function<void(int, int)>& body);
    
    // Solver settings (configurable)
    double reg_min_;
    double reg_max_;
    double reg_increase_factor_;
    double reg_decrease_factor_;
    double trust_region_good_;
    double trust_region_poor_;
    int num_line_search_steps_;       // Number of line search candidates
    double min_linesearch_step_;      // Minimum line search step size
    double line_search_tolerance_;
    double quu_regularization_;
    double convergence_threshold_;
    
    // Cost norm configurations
    std::map<std::string, ilqr::NormParams> norm_params_;

    // Per-term scalar cost breakdown for xbar_[0]/ubar_[0], refreshed at the end of solve()
    std::map<std::string, double> cost_breakdown_;
    std::map<std::string, double> horizon_breakdown_;  // running-node sums + "terminal"
    void computeCostBreakdown();
    void addNodeCostBreakdown(int t, std::map<std::string, double>& out) const;

    // Nominal trajectories
    std::vector<Eigen::VectorXd> xbar_, ubar_;

    // TV-LQR gains
    std::vector<Eigen::MatrixXd> K_;     // Feedback gains
    std::vector<Eigen::VectorXd> kff_;   // Feedforward terms

    // Linearizations (A_t, B_t matrices)
    std::vector<Eigen::MatrixXd> A_, B_;

    // Cost quadratics
    std::vector<Eigen::VectorXd> lx_, lu_;          // Gradients
    std::vector<Eigen::MatrixXd> lxx_, luu_, lxu_;  // Hessians

    // Reference storage
    std::vector<Eigen::VectorXd> x_ref_, u_ref_;
    std::vector<Eigen::Vector3d> height_ref_;  // Height (torso z) reference trajectory

    // Value function
    Eigen::VectorXd VxN_;     // Terminal gradient
    Eigen::MatrixXd VxxN_;    // Terminal Hessian
    
    // Expected cost reduction: dV_[0] = linear, dV_[1] = quadratic
    Eigen::Vector2d dV_;

    // iLQR stages
    void forwardRolloutNominal();
    void computeLinearization();
    void computeCostQuadratics(const std::vector<Eigen::VectorXd>& x_ref,
                               const std::vector<Eigen::VectorXd>& u_ref);
    void backwardPass();
    bool forwardPassLineSearch(const Eigen::VectorXd& x0,
                               const std::vector<Eigen::VectorXd>& x_ref,
                               const std::vector<Eigen::VectorXd>& u_ref,
                               double& new_cost);
    
    // Symbolic cost derivatives
    void addHeightCostDerivatives(int t, double goal_z);
    void addVelocityCostDerivatives(int t);  // SEPARATE velocity tracking
    void addJointVelCostDerivatives(int t);  // Joint velocity damping
    void addUprightCostDerivatives(int t);
    void addBalanceCostDerivatives(int t);
    void addPelvisFeetCostDerivatives(int t);
    void addWalkCostDerivatives(int t);

    // Frozen balance support anchor (see updateSupportAnchors() in ilqr.cpp, work-log Phase 30):
    // per horizon node, which feet are in stance and where each stance foot is planted (xy).
    struct SupportAnchor {
        bool left = false, right = false;
        Eigen::Vector2d foot_l = Eigen::Vector2d::Zero();
        Eigen::Vector2d foot_r = Eigen::Vector2d::Zero();
        // Foot-anchor cost (Step D): 3D planted position of each stance foot body
        Eigen::Vector3d plant_l = Eigen::Vector3d::Zero();
        Eigen::Vector3d plant_r = Eigen::Vector3d::Zero();
        // Balance target offset added to the segment projection (zero in "segment" mode)
        Eigen::Vector2d target_offset = Eigen::Vector2d::Zero();
        // Gait cost (Phase 33): swing flag and target foot-body height per foot
        bool swing_l = false, swing_r = false;
        double gait_h_l = 0.0, gait_h_r = 0.0;
        Eigen::Vector2d gait_xy_l = Eigen::Vector2d::Zero(), gait_xy_r = Eigen::Vector2d::Zero();
    };
    std::vector<SupportAnchor> support_anchor_;  // size N_+1, refreshed once per iteration
    Eigen::Vector2d balance_foot_offset_ = Eigen::Vector2d::Zero();  // foot-frame sole-center offset
    Eigen::Vector2d footSupportPoint(const Eigen::VectorXd& x, int ee) const;
    void updateSupportAnchors();
    bool balanceTarget(int t, const Eigen::Vector2d& p_cp, Eigen::Vector2d& pcp) const;
    // "reference" balance target: per absolute reference step, refCoM_xy - PCP(refCoM_xy) on the
    // reference's own stance-foot segment. Reference data is fixed, so it is cached lazily.
    bool balance_target_reference_ = false;
    bool balance_all_feet_ = false;
    // Gait (swing-foot height) cost, Phase 33
    // s_out (optional): swing phase s in (0, 1) at t_abs, as used for the sin profile
    double gaitTargetHeight(int ee, int t_abs, bool& swing, double* s_out = nullptr) const;
    double refFootZ(int ee, int t_abs) const;
    double gaitCostAt(const Eigen::VectorXd& x, int t) const;
    void addGaitCostDerivatives(int t);
    std::vector<Eigen::Vector2d> ref_balance_offset_;
    std::vector<char> ref_balance_offset_valid_;
    Eigen::Vector2d referenceBalanceOffset(int t_abs);
    double balanceCostAt(const Eigen::VectorXd& x, int t) const;

    // Stance-foot anchoring (Step D). Memory across MPC steps of where each currently-planted
    // foot LANDED (absolute step of landing + 3D position), so a foot that slides is pulled
    // back rather than re-anchored where it slid to.
    bool planted_valid_[2] = {false, false};
    Eigen::Vector3d planted_pos_[2] = {Eigen::Vector3d::Zero(), Eigen::Vector3d::Zero()};
    int last_t0_seen_ = -1;
    void updatePlantedFeet(const Eigen::VectorXd& x0);
    double footAnchorCostAt(const Eigen::VectorXd& x, int t) const;
    void addFootAnchorCostDerivatives(int t);

    // Utilities
    double computeTotalCost(const std::vector<Eigen::VectorXd>& x_traj,
                            const std::vector<Eigen::VectorXd>& u_traj,
                            const std::vector<Eigen::VectorXd>& x_ref,
                            const std::vector<Eigen::VectorXd>& u_ref);
};