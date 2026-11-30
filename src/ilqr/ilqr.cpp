#include "ilqr/ilqr.hpp"
#include "ilqr/cost.hpp"
#include <iostream>
#include <iomanip>
#include <chrono>
#include <cmath>

#ifdef ENABLE_PROFILING
#include <map>
#include <vector>
struct ProfileData {
    std::vector<double> times;
};
extern std::map<std::string, ProfileData> prof_data;
#endif

iLQR::iLQR(RobotUtils& robot, int N, double dt, const std::string& urdf_path) 
        : robot_(robot), derivatives_(urdf_path, true),
          N_(N), dt_(dt), reg_lambda_(1e-6), max_iterations_(10), tolerance_(1e-4),
          reg_min_(1e-6), reg_max_(100.0), reg_increase_factor_(10.0), reg_decrease_factor_(10.0),
          trust_region_good_(0.75), trust_region_poor_(0.25),
          num_line_search_steps_(10), min_linesearch_step_(1e-3),
          line_search_tolerance_(1e-6), quu_regularization_(1e-4), convergence_threshold_(1e-8) {
    // Set up all the storage for trajectories, gains, and derivatives
    int nx = robot_.nx();
    int nu = robot_.nu();
    xbar_.resize(N_ + 1);
    ubar_.resize(N_);
    K_.resize(N_);
    kff_.resize(N_);
    A_.resize(N_);
    B_.resize(N_);
    lx_.resize(N_ + 1);
    lu_.resize(N_);
    lxx_.resize(N_ + 1);
    luu_.resize(N_);
    lxu_.resize(N_);
    
    // Initialize expected reduction vector
    dV_.setZero();
    
    for (int t = 0; t <= N_; ++t) {
        xbar_[t] = Eigen::VectorXd::Zero(nx);
        lx_[t] = Eigen::VectorXd::Zero(nx);
        lxx_[t] = Eigen::MatrixXd::Zero(nx, nx);
    }
    for (int t = 0; t < N_; ++t) {
        ubar_[t] = Eigen::VectorXd::Zero(nu);
        lu_[t] = Eigen::VectorXd::Zero(nu);
        K_[t] = Eigen::MatrixXd::Zero(nu, nx);
        kff_[t] = Eigen::VectorXd::Zero(nu);
        A_[t] = Eigen::MatrixXd::Zero(nx, nx);
        B_[t] = Eigen::MatrixXd::Zero(nx, nu);
        lxx_[t] = Eigen::MatrixXd::Zero(nx, nx);
        luu_[t] = Eigen::MatrixXd::Zero(nu, nu);
        lxu_[t] = Eigen::MatrixXd::Zero(nx, nu);
    }
    std::cout << "iLQR initialized with horizon N=" << N_ << ", dt=" << dt_ << std::endl;
    // Set body names for Pelvis/Feet cost derivatives (must be called after robot body names are set)
    derivatives_.setPelvisFeetBodyNames(
        robot_.getPelvisBodyName(),
        robot_.getRightFootBodyName(),
        robot_.getLeftFootBodyName()
    );
    derivatives_.setWalkBodyNames(
        robot_.getTorsoBodyName(),
        robot_.getPelvisBodyName(),
        robot_.getRightFootBodyName(),
        robot_.getLeftFootBodyName(),
        robot_.getWaistLowerBodyName()
    );
}

void iLQR::initializeWithReference(const Eigen::VectorXd& x0,
                                  const std::vector<Eigen::VectorXd>& x_ref,
                                  const std::vector<Eigen::VectorXd>& u_ref,
                                  const std::vector<Eigen::Vector3d>& height_ref,
                                  const std::vector<Eigen::VectorXd>* prev_xbar,
                                  const std::vector<Eigen::VectorXd>* prev_ubar) {
    
    // Store height reference
    height_ref_ = height_ref;
    
    xbar_[0] = x0;
    
    // INITIAL GUESS STRATEGY SELECTION
    // 0 = Zero Control (baseline)
    // 1 = Gravity Compensation (recommended)
    int strategy = 1;  // Use gravity compensation for best performance
    
    // Use warm start if available
    if (prev_xbar && prev_ubar && 
        prev_xbar->size() == xbar_.size() && prev_ubar->size() == ubar_.size()) {
        
        // Previous plan's prediction for the new first node (used by the closed-loop warm start)
        warm_pred0_ = (*prev_xbar)[1];
        warm_pred_valid_ = true;

        // Shift the entire previous solution forward by one timestep
        for (int t = 0; t < N_ - 1; ++t) {
            ubar_[t] = (*prev_ubar)[t + 1];
        }
        ubar_[N_ - 1] = (*prev_ubar)[N_ - 1];
        
        for (int t = 0; t < N_ - 1; ++t) {
            xbar_[t + 1] = (*prev_xbar)[t + 2];
        }
        robot_.beginRollout();
        robot_.rolloutOneStep(xbar_[N_ - 1], ubar_[N_ - 1], xbar_[N_]);
        
    } else {
        warm_pred_valid_ = false;
        // COLD START - Apply selected strategy
        
        if (strategy == 0) {
            // Zero Control (baseline)
            std::cout << "Initial Guess Strategy: Zero Control" << std::endl;
            for (int t = 0; t < N_; ++t) {
                ubar_[t] = Eigen::VectorXd::Zero(robot_.nu());
            }
            
        } else if (strategy == 1) {
            // Gravity Compensation (recommended)
            std::cout << "Initial Guess Strategy: Gravity Compensation" << std::endl;
            
            // Compute gravity compensation using built-in function
            Eigen::VectorXd u_gravity;
            robot_.computeGravComp(u_gravity);
            
            for (int t = 0; t < N_; ++t) {
                ubar_[t] = u_gravity;  // Same gravity compensation for all steps
            }
            
        } else {
            // Default: Zero control
            std::cout << "Initial Guess Strategy: Default (Zero Control)" << std::endl;
            for (int t = 0; t < N_; ++t) {
                ubar_[t] = Eigen::VectorXd::Zero(robot_.nu());
            }
        }
        
        // Forward rollout to ensure consistent trajectory
        robot_.beginRollout();
        for (int t = 0; t < N_; ++t) {
            robot_.rolloutOneStep(xbar_[t], ubar_[t], xbar_[t + 1]);
        }
    }
}

void iLQR::forwardRolloutNominal() {
    // Roll out trajectory using current controls
    robot_.beginRollout();
    for (int t = 0; t < N_; ++t) {
        robot_.rolloutOneStep(xbar_[t], ubar_[t], xbar_[t + 1]);
    }
}

void iLQR::setNumThreads(int n) {
    pool_.reset();
    if (n > 1) pool_ = std::make_unique<ilqr::ThreadPool>(n);
    robot_.setNumWorkers(n > 1 ? n : 0);
}

void iLQR::parallelFor(int begin, int end, const std::function<void(int, int)>& body) {
    if (pool_) {
        pool_->parallelFor(begin, end, body);
    } else {
        for (int i = begin; i < end; ++i) body(i, 0);
    }
}

// Closed-loop warm start (docs/work-log.md Phase 35, Phase E). With a persistent mismatch between
// the measured state and the previous plan (noise, delay, model error), rolling the shifted
// controls out OPEN-loop from the measured state drifts away from the plan (measured: warm-start
// cost 13-20x the solved cost under 0.02 m/s velocity noise). Rolling them out with the previous
// feedback gains steers back toward the plan instead. The shifted node t is the previous node
// t+1, so it uses K_[t+1] (K_ still holds the previous solve's gains here) and the previous
// prediction xbar[t+1] (node 0: warm_pred0_). The cheaper of the two rollouts is kept; since
// iteration 0 re-rolls ubar_ open-loop from x0, storing the closed-loop controls in ubar_ makes
// that rollout reproduce the closed-loop trajectory exactly.
void iLQR::warmStartClosedLoop(const Eigen::VectorXd& x0, const std::vector<Eigen::VectorXd>& x_ref,
                               const std::vector<Eigen::VectorXd>& u_ref) {
    std::vector<Eigen::VectorXd> xo(N_ + 1), xc(N_ + 1), uc(N_);
    xo[0] = x0;
    xc[0] = x0;
    robot_.beginRollout();
    for (int t = 0; t < N_; ++t) robot_.rolloutOneStep(xo[t], ubar_[t], xo[t + 1]);
    robot_.beginRollout();
    try {
        for (int t = 0; t < N_; ++t) {
            const Eigen::VectorXd& pred = (t == 0) ? warm_pred0_ : xbar_[t];
            const Eigen::MatrixXd& K = K_[std::min(t + 1, N_ - 1)];
            uc[t] = ubar_[t] + K * (xc[t] - pred);
            robot_.rolloutOneStep(xc[t], uc[t], xc[t + 1]);
        }
    } catch (const std::exception&) {
        return;  // keep the open-loop warm start
    }
    const double cost_open = computeTotalCost(xo, ubar_, x_ref, u_ref);
    const double cost_closed = computeTotalCost(xc, uc, x_ref, u_ref);
    if (std::isfinite(cost_closed) && cost_closed < cost_open) {
        ubar_ = uc;
        stats_.warm_closed_loop = 1;
    }
}

void iLQR::computeLinearization() {
    // Compute A_t, B_t matrices via finite differences. Nodes are independent: each starts from
    // a full copy of the live state (RobotUtils::linearizeDynamicsFD), so they run in parallel.
    parallelFor(0, N_, [&](int t, int) {
        robot_.linearizeDynamicsFD(xbar_[t], ubar_[t], A_[t], B_[t]);
    });
}

// Get norm params with default fallback
inline ilqr::NormParams getNormParams(const std::map<std::string, ilqr::NormParams>& norm_params, 
                                     const std::string& key) {
    auto it = norm_params.find(key);
    return (it != norm_params.end()) ? it->second : ilqr::NormParams{ilqr::NormType::Quadratic, 1.0, 1.0};
}

void iLQR::computeCostQuadratics(const std::vector<Eigen::VectorXd>& x_ref,
                                 const std::vector<Eigen::VectorXd>& u_ref) {
    // Store references for backward pass
    x_ref_ = x_ref;
    u_ref_ = u_ref;
    
    // Compute cost gradients and Hessians for all time steps. Each node writes only its own
    // lx_[t] / lu_[t] / lxx_[t] / luu_[t] / lxu_[t], so nodes run in parallel; node 0 runs first
    // on its own so that symDerivatives' lazily built CasADi functions are created before any
    // worker thread can race on building them.
    auto node = [&](int t, int) {
        Eigen::VectorXd x_err = xbar_[t] - x_ref[t];
        Eigen::VectorXd u_err = ubar_[t] - u_ref[t];
        
        // Tracking cost gradients
        lx_[t] = robot_.Q() * x_err;
        
        // Control cost: use norm-based formulation (DeepMind Cosh norm)
        double w_control = robot_.R()(0, 0);  // Extract weight from R matrix
        ilqr::NormParams control_norm = getNormParams(norm_params_, "control");
        Eigen::VectorXd lu_control(robot_.nu());
        ilqr::applyNormGradient(u_err, control_norm, lu_control);
        lu_[t] = w_control * lu_control;
        
        // Tracking cost hessians
        lxx_[t] = robot_.Q();
        // Control cost Hessian: use norm-based formulation
        Eigen::MatrixXd luu_control(robot_.nu(), robot_.nu());
        ilqr::applyNormHessian(u_err, control_norm, luu_control);
        luu_[t] = w_control * luu_control;
        lxu_[t] = Eigen::MatrixXd::Zero(robot_.nx(), robot_.nu());
        
        // ADD HEIGHT TRACKING DERIVATIVES if weight > 0
        if (robot_.getHeightWeight() > 0.0) {
            addHeightCostDerivatives(t, height_ref_[t](2));
        }
        
        // ADD CoM VELOCITY TRACKING DERIVATIVES if weight > 0 (SEPARATE from position)
        if (robot_.getVelocityWeight() > 0.0) {
            addVelocityCostDerivatives(t);
        }
        
        // ADD JOINT VELOCITY COST DERIVATIVES if weight > 0 (DeepMind "Joint Vel.")
        if (robot_.getJointVelWeight() > 0.0) {
            addJointVelCostDerivatives(t);
        }
        
        // ADD UPRIGHT COST DERIVATIVES if weight > 0
        if (robot_.getUprightWeight() > 0.0) {
            addUprightCostDerivatives(t);
        }
        
        // ADD BALANCE COST DERIVATIVES if weight > 0
        if (robot_.getBalanceWeight() > 0.0) {
            addBalanceCostDerivatives(t);
        }

        // ADD STANCE-FOOT ANCHORING DERIVATIVES (Step D; no-op when weight is 0)
        addFootAnchorCostDerivatives(t);
        addGaitCostDerivatives(t);
        
        // ADD PELVIS/FEET COST DERIVATIVES if weight > 0
        if (robot_.getPelvisFeetWeight() > 0.0) {
            addPelvisFeetCostDerivatives(t);
        }

        // ADD WALK COST DERIVATIVES if weight > 0
        if (robot_.getWalkWeight() > 0.0) {
            addWalkCostDerivatives(t);
        }
    };
    node(0, 0);
    parallelFor(1, N_, node);
    
    // Terminal cost (only joint limits, no control constraints)
    Eigen::VectorXd x_err_N = xbar_[N_] - x_ref[N_];
    lx_[N_] = robot_.Qf() * x_err_N;
    lxx_[N_] = robot_.Qf();
    
    // ADD TERMINAL HEIGHT TRACKING DERIVATIVES if weight > 0
    if (robot_.getHeightWeight() > 0.0) {
        addHeightCostDerivatives(N_, height_ref_[N_](2));
    }

    // ADD TERMINAL VELOCITY / JOINT-VELOCITY DERIVATIVES if weight > 0.
    // computeTotalCost() has always included both of these terms at the terminal node, but no
    // matching derivative was ever added here -- the same value-vs-gradient mismatch class as
    // docs/work-log.md Phase 16 (W_joint_vel > 0 in every shipped config). See Phase 30.
    if (robot_.getVelocityWeight() > 0.0) {
        addVelocityCostDerivatives(N_);
    }
    if (robot_.getJointVelWeight() > 0.0) {
        addJointVelCostDerivatives(N_);
    }

    // ADD TERMINAL UPRIGHT COST DERIVATIVES if weight > 0
    if (robot_.getUprightWeight() > 0.0) {
        addUprightCostDerivatives(N_);
    }
    
    // ADD TERMINAL BALANCE COST DERIVATIVES if weight > 0
    if (robot_.getBalanceWeight() > 0.0) {
        addBalanceCostDerivatives(N_);
    }
    addFootAnchorCostDerivatives(N_);
    addGaitCostDerivatives(N_);
    
    // ADD TERMINAL PELVIS/FEET COST DERIVATIVES if weight > 0
    if (robot_.getPelvisFeetWeight() > 0.0) {
        addPelvisFeetCostDerivatives(N_);
    }

    // ADD TERMINAL WALK COST DERIVATIVES if weight > 0
    if (robot_.getWalkWeight() > 0.0) {
        addWalkCostDerivatives(N_);
    }
    
    // Hard constraints now used (control clamping) - no soft constraint derivatives
}

void iLQR::setRegularization(double lambda) {
    reg_lambda_ = lambda;
}

void iLQR::setNormParams(const std::map<std::string, ilqr::NormParams>& norm_params) {
    norm_params_ = norm_params;  // Store for use in computeTotalCost
    derivatives_.setNormParams(norm_params);
}

void iLQR::configureSolver(double reg_min, double reg_max, double reg_increase_factor,
                          double reg_decrease_factor, double trust_region_good,
                          double trust_region_poor, int num_line_search_steps,
                          double min_linesearch_step, double line_search_tolerance,
                          double quu_regularization, double convergence_threshold) {
    reg_min_ = reg_min;
    reg_max_ = reg_max;
    reg_increase_factor_ = reg_increase_factor;
    reg_decrease_factor_ = reg_decrease_factor;
    trust_region_good_ = trust_region_good;
    trust_region_poor_ = trust_region_poor;
    num_line_search_steps_ = num_line_search_steps;
    min_linesearch_step_ = min_linesearch_step;
    line_search_tolerance_ = line_search_tolerance;
    quu_regularization_ = quu_regularization;
    convergence_threshold_ = convergence_threshold;
}

void iLQR::backwardPass() { 
    // Reset expected reduction
    dV_.setZero();
    
    // V_N(x_N) = l_f(x_N), so ∇V_N = ∇l_f and ∇²V_N = ∇²l_f
    VxN_ = lx_[N_];   // Terminal cost gradient
    VxxN_ = lxx_[N_]; // Terminal cost Hessian
    
    // Backward recursion starts with terminal cost derivatives
    Eigen::VectorXd Vx = VxN_;
    Eigen::MatrixXd Vxx = VxxN_;
    
    for (int t = N_ - 1; t >= 0; --t) {
        // Q-function quadratics with safe Eigen evaluation
        Eigen::VectorXd Atv = (A_[t].transpose() * Vx).eval();
        Eigen::VectorXd Btv = (B_[t].transpose() * Vx).eval();
        
        Eigen::VectorXd Qx = lx_[t] + Atv;
        Eigen::VectorXd Qu = lu_[t] + Btv;
        Eigen::MatrixXd Qxx = lxx_[t] + A_[t].transpose() * Vxx * A_[t];
        Eigen::MatrixXd Quu = luu_[t] + B_[t].transpose() * Vxx * B_[t];
        
        // Cross-term with safe construction
        Eigen::MatrixXd Qxu(robot_.nx(), robot_.nu());
        Qxu = lxu_[t];
        Qxu.noalias() += A_[t].transpose() * Vxx * B_[t];
        
        // Regularization for numerical stability (control form, Quu + mu*I). MJPC's
        // state-control form (Quu + mu*B'B, Qxu + mu*A'B) was tried in Phase 31 and removed:
        // with torque actuation its large-mu limit gain -(B'B)^-1 B'A is ~1e7, i.e. it makes
        // the feedback gains far LARGER, not smaller.
        Quu += reg_lambda_ * Eigen::MatrixXd::Identity(Quu.rows(), Quu.cols());
        
        // Check positive definiteness of Quu
        Eigen::LLT<Eigen::MatrixXd> llt(Quu);
        if (llt.info() != Eigen::Success) {
            Quu += 1e-4 * Eigen::MatrixXd::Identity(Quu.rows(), Quu.cols());
        }
        
        // Compute gains
        K_[t] = -Quu.ldlt().solve(Qxu.transpose());  // K = -Quu^{-1} Qux
        kff_[t] = -Quu.ldlt().solve(Qu);             // k = -Quu^{-1} Qu
        
        // Check for non-finite gains and throw exception
        if (!K_[t].allFinite() || !kff_[t].allFinite()) {
            std::cerr << "ERROR: Non-finite gains at timestep " << t << std::endl;
            std::cerr << "  This indicates numerical instability (ill-conditioned Quu)" << std::endl;
            throw std::runtime_error("Backward pass failed: non-finite gains at t=" + std::to_string(t));
        }

        // Compute expected cost reduction (for trust region ratio)
        dV_(0) += kff_[t].dot(Qu);                     // Linear term
        dV_(1) += 0.5 * kff_[t].dot(Quu * kff_[t]);    // Quadratic term
        
        // Value function update with safe evaluation (corrected formulas from iLQR.tex)
        Eigen::VectorXd KTQu = (K_[t].transpose() * Qu).eval();
        Eigen::VectorXd KTQuuk = (K_[t].transpose() * Quu * kff_[t]).eval();
        // Q_ux^T * d_k - Note: In our notation Qxu is (nx x nu), so Q_ux = Qxu^T is (nu x nx)
        // Therefore Q_ux^T = (Qxu^T)^T = Qxu, and Q_ux^T * d_k = Qxu * kff_[t]
        Eigen::VectorXd Qux_T_dk = (Qxu * kff_[t]).eval(); 
        
        // Correct formula: s_k = Q_x + K_k^T Q_uu d_k + K_k^T Q_u + Q_ux^T d_k
        Vx = Qx + KTQuuk + KTQu + Qux_T_dk;
        
        // Correct formula: S_k = Q_xx + K_k^T Q_uu K_k + K_k^T Q_ux + Q_ux^T K_k
        Vxx = Qxx + K_[t].transpose() * Quu * K_[t] + K_[t].transpose() * Qxu.transpose() + Qxu * K_[t];
        
        // Ensure Vxx stays symmetric
        Vxx = 0.5 * (Vxx + Vxx.transpose());
    }
}

bool iLQR::forwardPassLineSearch(const Eigen::VectorXd& x0,
                                const std::vector<Eigen::VectorXd>& x_ref,
                                const std::vector<Eigen::VectorXd>& u_ref,
                                double& new_cost) {
    
    // Compute baseline cost
    double baseline_cost = computeTotalCost(xbar_, ubar_, x_ref, u_ref);
    
    // Generate log-scaled line search alphas (DeepMind MJPC style)
    // Formula: alpha[i] = exp(log(min) + i * step) where step = (log(max) - log(min)) / (num_steps - 1)
    // Note: Generated in increasing order, but we'll iterate in REVERSE to try largest steps first
    std::vector<double> alphas(num_line_search_steps_);
    if (num_line_search_steps_ > 1) {
        double log_max = std::log(1.0);
        double log_min = std::log(min_linesearch_step_);
        double step = (log_max - log_min) / std::max(num_line_search_steps_ - 1, 1);
        for (int i = 0; i < num_line_search_steps_; ++i) {
            alphas[i] = std::exp(log_min + i * step);
        }
    } else if (num_line_search_steps_ == 1) {
        alphas[0] = 1.0;
    }
    
    // Line search with log-scaled alphas, largest step first; the FIRST candidate (in that
    // order) whose cost beats the baseline is accepted. Candidates are independent rollouts, so
    // they are evaluated in batches of numThreads() in parallel and then scanned in order: the
    // accepted candidate is exactly the one the sequential search would pick, and no batch past
    // it is evaluated (docs/work-log.md Phase 35, Phase B). With one thread, batch size 1 = the
    // original sequential loop.
    struct Candidate {
        std::vector<Eigen::VectorXd> x, u;
        double cost = 0.0;
        bool ok = false;
    };
    auto evaluate = [&](double alpha, Candidate& c) {
        c.x.assign(N_ + 1, Eigen::VectorXd());
        c.u.assign(N_, Eigen::VectorXd());
        c.x[0] = x0;
        c.ok = false;
        robot_.beginRollout();  // fresh, consistent seed from the live state for this candidate
        for (int t = 0; t < N_; ++t) {
            // Control law: u = ubar + alpha * k + K * (x - xbar)
            Eigen::VectorXd dx = c.x[t] - xbar_[t];
            c.u[t] = ubar_[t] + alpha * kff_[t] + K_[t] * dx;
            c.x[t + 1].resize(robot_.nx());
            try {
                robot_.rolloutOneStep(c.x[t], c.u[t], c.x[t + 1]);
            } catch (const std::exception&) {
                return;  // rollout failed: candidate rejected
            }
        }
        c.cost = computeTotalCost(c.x, c.u, x_ref, u_ref);
        c.ok = true;
    };

    const int batch = std::max(1, numThreads());
    std::vector<Candidate> cands(batch);
    for (int hi = num_line_search_steps_ - 1; hi >= 0; hi -= batch) {
        const int n = std::min(batch, hi + 1);  // candidates alphas[hi], alphas[hi-1], ...
        parallelFor(0, n, [&](int j, int) { evaluate(alphas[hi - j], cands[j]); });
        for (int j = 0; j < n; ++j) {
            // Accept if cost decreased (simple sufficient decrease condition)
            if (cands[j].ok && cands[j].cost < baseline_cost - line_search_tolerance_) {
                xbar_ = std::move(cands[j].x);
                ubar_ = std::move(cands[j].u);
                new_cost = cands[j].cost;
                const double alpha = alphas[hi - j];
                stats_.alpha_min = (stats_.accepted == 0) ? alpha : std::min(stats_.alpha_min, alpha);
                ++stats_.accepted;
                return true;
            }
        }
    }
    
    // If no alpha worked, line search failed
    new_cost = baseline_cost;
    return false;  // CRITICAL FIX: Signal that the line search failed
}

// ============================================================================
// Helper functions for residual computation
// ============================================================================

// Extract torso z-axis from quaternion for upright cost
inline Eigen::Vector3d computeTorsoZAxis(const Eigen::VectorXd& x) {
    // MuJoCo state: [x,y,z,qw,qx,qy,qz,...]
    double qw = x(3), qx = x(4), qy = x(5), qz = x(6);
    return Eigen::Vector3d(
        2.0 * (qx*qz + qw*qy),
        2.0 * (qy*qz - qw*qx),
        1.0 - 2.0 * (qx*qx + qy*qy)
    );
}

// Capture point: CP = com_xy + omega_0 * base_vel_xy, world frame.
// x[nq+0], x[nq+1] = world-frame base linear velocity (MuJoCo convention).
// omega_0 MUST be the same value symDerivatives::symBalanceResidual() uses for its own internal
// capture-point term (derivatives_.getBalanceTimeConstant(), i.e. the configured
// `balance_time_constant`, NOT a hardcoded literal) -- otherwise the numeric cost VALUE computed
// here (used by the line search to accept/reject a step) and the ANALYTIC gradient/Hessian
// computed from the cached symbolic function disagree on what the balance cost even measures.
// This was previously hardcoded to 0.3 regardless of config, silently ignoring
// `balance_time_constant: 0.2` in config_h1.yaml -- see docs/work-log.md Phase 20.
inline Eigen::Vector2d computeCapturePoint(const Eigen::VectorXd& x, const Eigen::Vector3d& p_com, int nq,
                                           double omega_0) {
    return Eigen::Vector2d(
        p_com(0) + x(nq + 0) * omega_0,
        p_com(1) + x(nq + 1) * omega_0
    );
}

// Project capture point onto foot line segment [foot_l, foot_r] (clamp t in [0,1])
// Single-stance: pass same point for both endpoints
inline Eigen::Vector2d computePCP(const Eigen::Vector2d& cp,
                                   const Eigen::Vector2d& foot_l,
                                   const Eigen::Vector2d& foot_r) {
    Eigen::Vector2d seg = foot_r - foot_l;
    double len_sq = seg.squaredNorm();
    if (len_sq < 1e-6) return foot_l;
    double t = std::clamp((cp - foot_l).dot(seg) / len_sq, 0.0, 1.0);
    return foot_l + t * seg;
}

// Standing factor S = z / sqrt(z^2 + 0.45^2) - 0.4  (DeepMind walk.cc)
// Positive only when robot is sufficiently upright; gates balance and walk costs
inline double computeSfactor(double z_torso) {
    return z_torso / std::sqrt(z_torso * z_torso + 0.45 * 0.45) - 0.4;
}

// Compute support center from stance feet.
// NOTE: confirmed dead code (no call sites) as of docs/work-log.md Phase 22 -- if this is ever
// revived, `t` here needs to be the ABSOLUTE simulation step, not a bare horizon-local index (see
// iLQR::setGlobalTimeOffset()'s doc comment for why: isStance()/getEEReference() index directly
// into the un-windowed reference/contact-schedule arrays).
inline Eigen::Vector2d computeSupportCenter(const RobotUtils& robot, int t) {
    bool left_stance = robot.isStance(0, t);
    bool right_stance = robot.isStance(1, t);
    
    if (left_stance && right_stance) {
        Eigen::Vector3d left_foot = robot.getEEReference(t, 0);
        Eigen::Vector3d right_foot = robot.getEEReference(t, 1);
        return Eigen::Vector2d(
            0.5 * (left_foot(0) + right_foot(0)),
            0.5 * (left_foot(1) + right_foot(1))
        );
    } else if (left_stance) {
        Eigen::Vector3d left_foot = robot.getEEReference(t, 0);
        return left_foot.head<2>();
    } else {                            // right_stance only
        Eigen::Vector3d right_foot = robot.getEEReference(t, 1);
        return right_foot.head<2>();
    }
}

// ============================================================================
// Frozen support anchor for the balance cost (docs/work-log.md Phase 30, plan Step B)
// ============================================================================
// Why frozen: the balance target (projected capture point, PCP) depends on where the stance
// feet are. Since Phase 18 that was the LIVE foot position of whatever trajectory was being
// scored, so the line-search cost VALUE could drop simply by moving a "stance" foot under the
// capture point, while the symbolic GRADIENT treated the foot as fixed. Under real gravity this
// made the optimizer lift and move a planted foot (T-pose, Phase 29). A foot in stance is
// physically planted, so its anchor is where its current stance phase began:
//   - stance continuously from now (t=0)  -> measured foot position (xbar_[0] == x0)
//   - (re)lands later inside the horizon  -> nominal foot position at its landing node
// Computed once per iLQR iteration from the nominal trajectory, then held fixed for that
// iteration's cost value, line search and gradient, so all three score the same objective.
// Offset, at absolute reference step t_abs, from the reference pose's own balance-segment target
// to its CoM: refCoM_xy - PCP(refCoM_xy, reference stance feet). Zero when no reference foot is
// in stance. The reference velocity is not used (target posture, not a capture point).
Eigen::Vector2d iLQR::referenceBalanceOffset(int t_abs) {
    const auto& xr = robot_.x_ref_full_;
    if (xr.empty()) return Eigen::Vector2d::Zero();
    const int idx = std::clamp(t_abs, 0, (int)xr.size() - 1);
    if (ref_balance_offset_.size() != xr.size()) {
        ref_balance_offset_.assign(xr.size(), Eigen::Vector2d::Zero());
        ref_balance_offset_valid_.assign(xr.size(), 0);
    }
    if (!ref_balance_offset_valid_[idx]) {
        const bool l = balance_all_feet_ || robot_.isStance(0, t_abs);
        const bool r = balance_all_feet_ || robot_.isStance(1, t_abs);
        Eigen::Vector2d off = Eigen::Vector2d::Zero();
        if (balance_all_feet_) {
            const Eigen::Vector2d com = robot_.computeCoM(xr[idx]).head<2>();
            off = com - 0.5 * (footSupportPoint(xr[idx], 0) + footSupportPoint(xr[idx], 1));
        } else if (l || r) {
            const Eigen::Vector2d com = robot_.computeCoM(xr[idx]).head<2>();
            const Eigen::Vector2d fl = footSupportPoint(xr[idx], l ? 0 : 1);
            const Eigen::Vector2d fr = footSupportPoint(xr[idx], r ? 1 : 0);
            off = com - computePCP(com, fl, fr);
        }
        ref_balance_offset_[idx] = off;
        ref_balance_offset_valid_[idx] = 1;
    }
    return ref_balance_offset_[idx];
}

void iLQR::updateSupportAnchors() {
    support_anchor_.assign(N_ + 1, SupportAnchor{});
    if (balance_target_reference_) {
        for (int t = 0; t <= N_; ++t) support_anchor_[t].target_offset = referenceBalanceOffset(t0_global_ + t);
    }
    for (int ee = 0; ee < 2; ++ee) {
        int phase_start = -1;  // node where the current stance phase began (-1 = in swing)
        for (int t = 0; t <= N_; ++t) {
            bool stance = robot_.isStance(ee, t0_global_ + t);
            if (stance && phase_start < 0) phase_start = t;
            if (!stance) phase_start = -1;
            SupportAnchor& a = support_anchor_[t];
            (ee == 0 ? a.left : a.right) = stance;
            if (!stance) {
                // Swing foot: balance support point (all_feet mode) frozen at its nominal
                // position for this iteration, and the gait height target for this node.
                if (balance_all_feet_) (ee == 0 ? a.foot_l : a.foot_r) = footSupportPoint(xbar_[t], ee);
                bool swing = false;
                double s = 0.0;
                const double h = gaitTargetHeight(ee, t0_global_ + t, swing, &s);
                (ee == 0 ? a.swing_l : a.swing_r) = swing;
                (ee == 0 ? a.gait_h_l : a.gait_h_r) = h;
                // Foot placement: the reference foot's xy at this step (its swing path)
                const int n_ref = (int)robot_.ee_pos_ref_full_.size();
                if (n_ref > 0) {
                    (ee == 0 ? a.gait_xy_l : a.gait_xy_r) =
                        robot_.ee_pos_ref_full_[std::clamp(t0_global_ + t, 0, n_ref - 1)][ee].head<2>() +
                        (10 * s * s * s - 15 * s * s * s * s + 6 * s * s * s * s * s) * placement_offset_;
                }
            }
            if (stance) {
                (ee == 0 ? a.foot_l : a.foot_r) = footSupportPoint(xbar_[phase_start], ee);
                // Foot-anchor target: where the foot is planted. Feet planted continuously from
                // now use the remembered landing position (updatePlantedFeet); feet landing later
                // in the horizon use the nominal position at their landing node.
                Eigen::Vector3d plant = (phase_start == 0 && planted_valid_[ee])
                                            ? planted_pos_[ee]
                                            : robot_.computeEEPos(xbar_[phase_start], ee);
                if (!(phase_start == 0 && planted_valid_[ee])) {
                    plant(2) = refFootZ(ee, t0_global_ + phase_start);  // land on the ground (see updatePlantedFeet)
                }
                (ee == 0 ? a.plant_l : a.plant_r) = plant;
            }
        }
    }
}

// Remember where each currently-planted foot landed (docs/work-log.md Phase 30, Step D).
// Called once per solve() with the measured state, before the support anchors are built.
// A foot keeps its remembered landing position while it stays in stance on consecutive MPC
// steps; it is (re)planted at its measured position when a stance phase starts, or when the
// MPC clock jumps (first call / non-consecutive step).
void iLQR::updatePlantedFeet(const Eigen::VectorXd& x0) {
    const bool consecutive = (last_t0_seen_ >= 0 && t0_global_ == last_t0_seen_ + 1);
    for (int ee = 0; ee < 2; ++ee) {
        if (!robot_.isStance(ee, t0_global_)) {
            planted_valid_[ee] = false;
            continue;
        }
        const bool was_stance = consecutive && robot_.isStance(ee, t0_global_ - 1);
        if (!planted_valid_[ee] || !was_stance) {
            planted_pos_[ee] = robot_.computeEEPos(x0, ee);
            // Height: the reference's stance foot height, not where the foot happens to be --
            // a foot still descending at the scheduled touchdown must not be pinned in the air.
            planted_pos_[ee](2) = refFootZ(ee, t0_global_);
            planted_valid_[ee] = true;
        }
    }
    last_t0_seen_ = t0_global_;
}

// Scalar foot-anchor cost at node t against the frozen planted positions.
double iLQR::footAnchorCostAt(const Eigen::VectorXd& x, int t) const {
    const double w = robot_.getFootAnchorWeight();
    if (w <= 0.0) return 0.0;
    const SupportAnchor& a = support_anchor_[t];
    ilqr::NormParams norm = getNormParams(norm_params_, "foot_anchor");
    double c = 0.0;
    if (a.left)  c += w * ilqr::applyNorm(Eigen::VectorXd(robot_.computeEEPos(x, 0) - a.plant_l), norm);
    if (a.right) c += w * ilqr::applyNorm(Eigen::VectorXd(robot_.computeEEPos(x, 1) - a.plant_r), norm);
    return c;
}

void iLQR::addFootAnchorCostDerivatives(int t) {
    const double w = robot_.getFootAnchorWeight();
    if (w <= 0.0) return;
    const SupportAnchor& a = support_anchor_[t];
    for (int ee = 0; ee < 2; ++ee) {
        if (!(ee == 0 ? a.left : a.right)) continue;
        const Eigen::Vector3d& anchor = (ee == 0) ? a.plant_l : a.plant_r;
        lx_[t]  += derivatives_.FootAnchorGrad(xbar_[t], ee, anchor, w);
        lxx_[t] += derivatives_.FootAnchorHess(xbar_[t], ee, anchor, w);
    }
}

// Gait target height of foot `ee` at absolute step t_abs. If the contact schedule has the foot in
// swing at t_abs, find that swing phase [start, end] in the schedule (searching at most 1000 steps
// each way) and return z_ref(t_abs) + step_height * sin(pi * s), s = (t_abs - start + 1) /
// (len + 1) in (0, 1), where z_ref is the reference foot-body height. swing = false otherwise.
// Reference height of foot body `ee` at absolute step t_abs (clamped to the reference length).
double iLQR::refFootZ(int ee, int t_abs) const {
    const int n_ref = (int)robot_.ee_pos_ref_full_.size();
    return n_ref > 0 ? robot_.ee_pos_ref_full_[std::clamp(t_abs, 0, n_ref - 1)][ee](2) : 0.0;
}

double iLQR::gaitTargetHeight(int ee, int t_abs, bool& swing, double* s_out) const {
    swing = false;
    if (robot_.getGaitWeight() <= 0.0 || robot_.isStance(ee, t_abs)) return 0.0;
    int start = t_abs, end = t_abs;
    while (start > 0 && t_abs - start < 1000 && !robot_.isStance(ee, start - 1)) --start;
    while (end - t_abs < 1000 && !robot_.isStance(ee, end + 1)) ++end;
    const int len = end - start + 1;
    const double s = double(t_abs - start + 1) / double(len + 1);
    swing = true;
    if (s_out) *s_out = s;
    // Base height = the reference foot height at the last STANCE step before this swing (not at
    // t_abs: a reference that already contains a swing lift would otherwise double the bump).
    return refFootZ(ee, start - 1) + robot_.getGaitStepHeight() * std::sin(M_PI * s);
}

double iLQR::gaitCostAt(const Eigen::VectorXd& x, int t) const {
    const double w = robot_.getGaitWeight();
    if (w <= 0.0) return 0.0;
    const double w_xy = robot_.getGaitXYWeight();
    const SupportAnchor& a = support_anchor_[t];
    ilqr::NormParams norm = getNormParams(norm_params_, "gait");
    double c = 0.0;
    for (int ee = 0; ee < 2; ++ee) {
        if (!(ee == 0 ? a.swing_l : a.swing_r)) continue;
        const Eigen::Vector3d p = robot_.computeEEPos(x, ee);
        Eigen::VectorXd r(1);
        r(0) = p(2) - (ee == 0 ? a.gait_h_l : a.gait_h_r);
        c += w * ilqr::applyNorm(r, norm);
        if (w_xy > 0.0) {
            Eigen::VectorXd rxy = p.head<2>() - (ee == 0 ? a.gait_xy_l : a.gait_xy_r);
            c += w_xy * ilqr::applyNorm(rxy, norm);
        }
    }
    return c;
}

void iLQR::addGaitCostDerivatives(int t) {
    const double w = robot_.getGaitWeight();
    if (w <= 0.0) return;
    const SupportAnchor& a = support_anchor_[t];
    for (int ee = 0; ee < 2; ++ee) {
        if (!(ee == 0 ? a.swing_l : a.swing_r)) continue;
        const double h = (ee == 0) ? a.gait_h_l : a.gait_h_r;
        lx_[t]  += derivatives_.FootHeightGrad(xbar_[t], ee, h, w);
        lxx_[t] += derivatives_.FootHeightHess(xbar_[t], ee, h, w);
        const double w_xy = robot_.getGaitXYWeight();
        if (w_xy > 0.0) {
            const Eigen::Vector2d& g = (ee == 0) ? a.gait_xy_l : a.gait_xy_r;
            lx_[t]  += derivatives_.FootXYGrad(xbar_[t], ee, g, w_xy);
            lxx_[t] += derivatives_.FootXYHess(xbar_[t], ee, g, w_xy);
        }
    }
}

// Ground-plane support point of foot `ee` (0 = left, 1 = right): the foot body origin plus the
// configured sole-center offset expressed in the foot's own heading (balance_foot_offset_), so
// the balance target sits under the sole rather than at the ankle joint.
Eigen::Vector2d iLQR::footSupportPoint(const Eigen::VectorXd& x, int ee) const {
    Eigen::Vector2d p = robot_.computeEEPos(x, ee).head<2>();
    if (balance_foot_offset_.isZero()) return p;
    const std::string& body = (ee == 0) ? robot_.getLeftFootBodyName() : robot_.getRightFootBodyName();
    Eigen::Vector2d fwd = robot_.computeBodyXAxis(x, body).head<2>();
    double n = fwd.norm();
    fwd = (n > 1e-9) ? Eigen::Vector2d(fwd / n) : Eigen::Vector2d(1.0, 0.0);
    Eigen::Vector2d left(-fwd.y(), fwd.x());
    return p + balance_foot_offset_.x() * fwd + balance_foot_offset_.y() * left;
}

// Balance target for node t given the capture point: projection of CP onto the support
// segment between the anchored stance feet (single stance: the stance foot itself). Returns
// false when no foot is in stance (aerial phase -> balance inactive).
bool iLQR::balanceTarget(int t, const Eigen::Vector2d& p_cp, Eigen::Vector2d& pcp) const {
    const SupportAnchor& a = support_anchor_[t];
    if (balance_all_feet_) {
        // MJPC legged-gait Balance: capture point vs the average of all feet, every node
        // (stance feet anchored, swing feet at their frozen nominal position).
        pcp = 0.5 * (a.foot_l + a.foot_r) + a.target_offset;
        return true;
    }
    if (!a.left && !a.right) return false;
    const Eigen::Vector2d& l = a.left ? a.foot_l : a.foot_r;
    const Eigen::Vector2d& r = a.right ? a.foot_r : a.foot_l;
    pcp = computePCP(p_cp, l, r) + a.target_offset;
    return true;
}

// Scalar balance cost w * rho(S * (CP - PCP)) at node t, against the frozen anchor.
// Adaptive foot placement (docs/work-log.md Phase 35, Phase E method A). The reference footholds
// are where a robot following the reference would step; a robot pushed off it must step where
// its own momentum carries it. Two error signals (see setFootPlacement()): the capture-point
// difference, or only its velocity part (Raibert-style). Per-axis gains: the forward gain is 0 by
// default, because the robot walks ~24 cm behind the reference at 0.5 m/s and a forward position
// term then shortens its steps and grows the lag (first version, saturated at the clamp).
void iLQR::updatePlacementOffset(const Eigen::VectorXd& x0) {
    placement_offset_.setZero();
    const int n_ref = (int)robot_.x_ref_full_.size();
    if (foot_placement_gain_.isZero() || n_ref == 0) return;
    const Eigen::VectorXd& xr = robot_.x_ref_full_[std::clamp(t0_global_, 0, n_ref - 1)];
    const int nq = robot_.nq();
    const double T = derivatives_.getBalanceTimeConstant();
    Eigen::Vector2d e;
    if (foot_placement_velocity_) {
        e = T * Eigen::Vector2d(x0(nq) - xr(nq), x0(nq + 1) - xr(nq + 1));
    } else {
        e = computeCapturePoint(x0, robot_.computeCoM(x0), nq, T) -
            computeCapturePoint(xr, robot_.computeCoM(xr), nq, T);
    }
    for (int i = 0; i < 2; ++i) {
        placement_offset_(i) = std::clamp(foot_placement_gain_(i) * e(i), -foot_placement_max_, foot_placement_max_);
    }
}

double iLQR::balanceCostAt(const Eigen::VectorXd& x, int t) const {
    double S = computeSfactor(x(2));
    if (S <= 0.0) return 0.0;
    Eigen::Vector3d p_com = robot_.computeCoM(x);
    Eigen::Vector2d p_cp = computeCapturePoint(x, p_com, robot_.nq(),
                                                derivatives_.getBalanceTimeConstant());
    Eigen::Vector2d pcp;
    if (!balanceTarget(t, p_cp, pcp)) return 0.0;
    Eigen::Vector2d residual = S * (p_cp - pcp);
    return ilqr::balanceCost(residual, robot_.getBalanceWeight(),
                             getNormParams(norm_params_, "balance"));
}

double iLQR::computeTotalCost(const std::vector<Eigen::VectorXd>& x_traj,
                             const std::vector<Eigen::VectorXd>& u_traj,
                             const std::vector<Eigen::VectorXd>& x_ref,
                             const std::vector<Eigen::VectorXd>& u_ref) {
    double total_cost = 0.0;
    
    // Running cost
    for (int t = 0; t < N_; ++t) {
        // Posture cost (joint angles [7:nq], Quadratic)
        Eigen::VectorXd x_err = x_traj[t] - x_ref[t];
        total_cost += ilqr::PostureCost(x_err, robot_.Q());
        
        // Control cost: use norm-based formulation (DeepMind Cosh norm)
        Eigen::VectorXd u_err = u_traj[t] - u_ref[t];
        double w_control = robot_.R()(0, 0);  // Extract weight
        ilqr::NormParams control_norm = getNormParams(norm_params_, "control");
        total_cost += w_control * ilqr::applyNorm(u_err, control_norm);
        
        // Height (torso z) cost
        if (robot_.getHeightWeight() > 0.0) {
            double residual = x_traj[t](2) - height_ref_[t](2);
            total_cost += ilqr::HeightCost(residual, robot_.getHeightWeight(), getNormParams(norm_params_, "height"));
        }
        
        // Velocity cost: 2D world-frame base xy velocity, zero target
        if (robot_.getVelocityWeight() > 0.0) {
            Eigen::Vector2d residual = x_traj[t].segment(robot_.nq(), 2);
            total_cost += ilqr::VelocityCost(residual, robot_.getVelocityWeight(), getNormParams(norm_params_, "velocity"));
        }

        // Joint velocity cost: all actuated-joint velocities, zero target (DeepMind "Joint Vel.").
        // NOTE: this term's gradient/Hessian were already being added to lx_/lxx_ every backward
        // pass via addJointVelCostDerivatives() (see computeLinearization()), but this cost value
        // itself was missing here -- meaning the line search's accept/reject decision was scoring
        // a DIFFERENT objective than the one the descent direction was computed for whenever
        // W_joint_vel > 0. See docs/work-log.md Phase 16.
        if (robot_.getJointVelWeight() > 0.0) {
            Eigen::VectorXd residual = x_traj[t].segment(robot_.nq() + 6, robot_.nv() - 6);
            total_cost += ilqr::JointVelCost(residual, robot_.getJointVelWeight(), getNormParams(norm_params_, "joint_vel"));
        }

        // Upright cost
        if (robot_.getUprightWeight() > 0.0) {
            Eigen::Vector3d residual = computeTorsoZAxis(x_traj[t]) - Eigen::Vector3d(0, 0, 1);
            total_cost += ilqr::uprightCost(residual, robot_.getUprightWeight(), getNormParams(norm_params_, "upright"));
        }
        
        // Balance cost: S*(CP - PCP), DeepMind formula, against the frozen support anchor
        if (robot_.getBalanceWeight() > 0.0) {
            total_cost += balanceCostAt(x_traj[t], t);
        }
        // Stance-foot anchoring (Step D)
        total_cost += footAnchorCostAt(x_traj[t], t);
        total_cost += gaitCostAt(x_traj[t], t);
        // Pelvis/Feet cost: 0.5*(z_foot_r+z_foot_l) - z_pelvis - 0.2 (RectifyLoss, one-sided)
        if (robot_.getPelvisFeetWeight() > 0.0) {
            double z_pelvis = robot_.computeBodyZPos(x_traj[t], robot_.getPelvisBodyName());
            double z_foot_r = robot_.computeBodyZPos(x_traj[t], robot_.getRightFootBodyName());
            double z_foot_l = robot_.computeBodyZPos(x_traj[t], robot_.getLeftFootBodyName());
            double residual = 0.5*(z_foot_r + z_foot_l) - z_pelvis - 0.2;
            total_cost += ilqr::PelvisFeetCost(residual, robot_.getPelvisFeetWeight(), getNormParams(norm_params_, "pelvis_feet"));
        }
        // Walk cost: S*(v_forward - speed_goal)
        if (robot_.getWalkWeight() > 0.0) {
            double S = computeSfactor(x_traj[t](2));
            if (S > 0.0) {
                Eigen::Vector2d fsum =
                    robot_.computeBodyXAxis(x_traj[t], robot_.getTorsoBodyName()).head<2>()
                  + robot_.computeBodyXAxis(x_traj[t], robot_.getPelvisBodyName()).head<2>()
                  + robot_.computeBodyXAxis(x_traj[t], robot_.getRightFootBodyName()).head<2>()
                  + robot_.computeBodyXAxis(x_traj[t], robot_.getLeftFootBodyName()).head<2>();
                double fnorm = fsum.norm();
                if (fnorm < 1e-6) fnorm = 1.0;
                Eigen::Vector2d forward = fsum / fnorm;
                Eigen::Vector2d com_vel = x_traj[t].segment(robot_.nq(), 2);
                double residual = S * (com_vel.dot(forward) - robot_.getSpeedGoal());
                total_cost += ilqr::WalkCost(residual, robot_.getWalkWeight(), getNormParams(norm_params_, "walk"));
            }
        }
    }

    // Terminal posture cost (joint angles [7:nq], Quadratic)
    Eigen::VectorXd x_err_N = x_traj[N_] - x_ref[N_];
    total_cost += ilqr::PostureCost(x_err_N, robot_.Qf());
    
    // Terminal height (torso z) cost
    if (robot_.getHeightWeight() > 0.0) {
        double residual = x_traj[N_](2) - height_ref_[N_](2);
        total_cost += ilqr::HeightCost(residual, robot_.getHeightWeight(), getNormParams(norm_params_, "height"));
    }
    
    // Terminal velocity cost: 2D world-frame base xy velocity, zero target
    if (robot_.getVelocityWeight() > 0.0) {
        Eigen::Vector2d residual = x_traj[N_].segment(robot_.nq(), 2);
        total_cost += ilqr::VelocityCost(residual, robot_.getVelocityWeight(), getNormParams(norm_params_, "velocity"));
    }

    // Terminal joint velocity cost (see the running-cost block above for why this is here)
    if (robot_.getJointVelWeight() > 0.0) {
        Eigen::VectorXd residual = x_traj[N_].segment(robot_.nq() + 6, robot_.nv() - 6);
        total_cost += ilqr::JointVelCost(residual, robot_.getJointVelWeight(), getNormParams(norm_params_, "joint_vel"));
    }

    // Terminal upright cost
    if (robot_.getUprightWeight() > 0.0) {
        Eigen::Vector3d residual = computeTorsoZAxis(x_traj[N_]) - Eigen::Vector3d(0, 0, 1);
        total_cost += ilqr::uprightCost(residual, robot_.getUprightWeight(), getNormParams(norm_params_, "upright"));
    }
    
    // Terminal balance cost: S*(CP - PCP)
    if (robot_.getBalanceWeight() > 0.0) {
        total_cost += balanceCostAt(x_traj[N_], N_);
    }
    total_cost += footAnchorCostAt(x_traj[N_], N_);
    total_cost += gaitCostAt(x_traj[N_], N_);

    // Terminal Pelvis/Feet cost
    if (robot_.getPelvisFeetWeight() > 0.0) {
        double z_pelvis = robot_.computeBodyZPos(x_traj[N_], robot_.getPelvisBodyName());
        double z_foot_r = robot_.computeBodyZPos(x_traj[N_], robot_.getRightFootBodyName());
        double z_foot_l = robot_.computeBodyZPos(x_traj[N_], robot_.getLeftFootBodyName());
        double residual = 0.5*(z_foot_r + z_foot_l) - z_pelvis - 0.2;
        total_cost += ilqr::PelvisFeetCost(residual, robot_.getPelvisFeetWeight(), getNormParams(norm_params_, "pelvis_feet"));
    }
    // Terminal walk cost: S*(v_forward - speed_goal).
    // Uses the base (free-joint) xy velocity, exactly like the running walk cost above and the
    // symbolic WalkGrad/WalkHess (derivatives.cpp buildWalkFunctions). This previously used
    // DeepMind's 0.5*(subtree_linvel(waist_lower) + base_vel) here only, so the terminal VALUE
    // scored a different velocity than both the running value and the gradient (Phase-16 class
    // mismatch whenever W_walk > 0). See docs/work-log.md Phase 30.
    if (robot_.getWalkWeight() > 0.0) {
        double S = computeSfactor(x_traj[N_](2));
        if (S > 0.0) {
            Eigen::Vector2d fsum =
                robot_.computeBodyXAxis(x_traj[N_], robot_.getTorsoBodyName()).head<2>()
              + robot_.computeBodyXAxis(x_traj[N_], robot_.getPelvisBodyName()).head<2>()
              + robot_.computeBodyXAxis(x_traj[N_], robot_.getRightFootBodyName()).head<2>()
              + robot_.computeBodyXAxis(x_traj[N_], robot_.getLeftFootBodyName()).head<2>();
            double fnorm = fsum.norm();
            if (fnorm < 1e-6) fnorm = 1.0;
            Eigen::Vector2d forward = fsum / fnorm;
            Eigen::Vector2d com_vel = x_traj[N_].segment(robot_.nq(), 2);
            double residual = S * (com_vel.dot(forward) - robot_.getSpeedGoal());
            total_cost += ilqr::WalkCost(residual, robot_.getWalkWeight(), getNormParams(norm_params_, "walk"));
        }
    }
    
    // UPDATE: Hard constraints now used (control clamping) - no soft constraint costs

    return total_cost;
}

// Per-term scalar cost breakdown for the step actually applied (t=0), so a divergence or an
// improvement can be attributed to a specific cost term instead of only the summed total.
// Deliberately duplicates (rather than refactors) computeTotalCost()'s t=0 body: that function
// runs many times per solve() inside the line search hot path and must not change behavior or
// slow down; this is a separate, one-shot-per-solve() computation purely for observability.
void iLQR::addNodeCostBreakdown(int t, std::map<std::string, double>& out) const {

    Eigen::VectorXd x_err = xbar_[t] - x_ref_[t];
    out["posture"] += ilqr::PostureCost(x_err, robot_.Q());

    Eigen::VectorXd u_err = ubar_[t] - u_ref_[t];
    double w_control = robot_.R()(0, 0);
    ilqr::NormParams control_norm = getNormParams(norm_params_, "control");
    out["control"] += w_control * ilqr::applyNorm(u_err, control_norm);

    if (robot_.getJointVelWeight() > 0.0) {
        Eigen::VectorXd residual = xbar_[t].segment(robot_.nq() + 6, robot_.nv() - 6);
        out["joint_vel"] += ilqr::JointVelCost(residual, robot_.getJointVelWeight(),
                                                           getNormParams(norm_params_, "joint_vel"));
    }

    if (robot_.getHeightWeight() > 0.0) {
        double residual = xbar_[t](2) - height_ref_[t](2);
        out["height"] += ilqr::HeightCost(residual, robot_.getHeightWeight(),
                                                       getNormParams(norm_params_, "height"));
    }
    if (robot_.getVelocityWeight() > 0.0) {
        Eigen::Vector2d residual = xbar_[t].segment(robot_.nq(), 2);
        out["velocity"] += ilqr::VelocityCost(residual, robot_.getVelocityWeight(),
                                                          getNormParams(norm_params_, "velocity"));
    }
    if (robot_.getUprightWeight() > 0.0) {
        Eigen::Vector3d residual = computeTorsoZAxis(xbar_[t]) - Eigen::Vector3d(0, 0, 1);
        out["upright"] += ilqr::uprightCost(residual, robot_.getUprightWeight(),
                                                        getNormParams(norm_params_, "upright"));
    }
    if (robot_.getBalanceWeight() > 0.0) {
        out["balance"] += balanceCostAt(xbar_[t], t);
    }
    if (robot_.getFootAnchorWeight() > 0.0) {
        out["foot_anchor"] += footAnchorCostAt(xbar_[t], t);
    }
    if (robot_.getGaitWeight() > 0.0) {
        out["gait"] += gaitCostAt(xbar_[t], t);
    }
    if (robot_.getPelvisFeetWeight() > 0.0) {
        double z_pelvis = robot_.computeBodyZPos(xbar_[t], robot_.getPelvisBodyName());
        double z_foot_r = robot_.computeBodyZPos(xbar_[t], robot_.getRightFootBodyName());
        double z_foot_l = robot_.computeBodyZPos(xbar_[t], robot_.getLeftFootBodyName());
        double residual = 0.5 * (z_foot_r + z_foot_l) - z_pelvis - 0.2;
        out["pelvis_feet"] += ilqr::PelvisFeetCost(residual, robot_.getPelvisFeetWeight(),
                                                               getNormParams(norm_params_, "pelvis_feet"));
    }
    if (robot_.getWalkWeight() > 0.0) {
        double S = computeSfactor(xbar_[t](2));
        if (S > 0.0) {
            Eigen::Vector2d fsum =
                robot_.computeBodyXAxis(xbar_[t], robot_.getTorsoBodyName()).head<2>()
              + robot_.computeBodyXAxis(xbar_[t], robot_.getPelvisBodyName()).head<2>()
              + robot_.computeBodyXAxis(xbar_[t], robot_.getRightFootBodyName()).head<2>()
              + robot_.computeBodyXAxis(xbar_[t], robot_.getLeftFootBodyName()).head<2>();
            double fnorm = fsum.norm();
            if (fnorm < 1e-6) fnorm = 1.0;
            Eigen::Vector2d forward = fsum / fnorm;
            Eigen::Vector2d com_vel = xbar_[t].segment(robot_.nq(), 2);
            double residual = S * (com_vel.dot(forward) - robot_.getSpeedGoal());
            out["walk"] += ilqr::WalkCost(residual, robot_.getWalkWeight(),
                                                      getNormParams(norm_params_, "walk"));
        }
    }
}

void iLQR::computeCostBreakdown() {
    cost_breakdown_.clear();
    addNodeCostBreakdown(0, cost_breakdown_);

    // Horizon sums of the same terms over the running nodes 0..N-1, plus "terminal" = the rest of
    // computeTotalCost() (terminal posture/height/velocity at node N), so the columns add up to
    // the total the solver optimizes. Shows which term a large horizon cost comes from even when
    // the applied node looks fine (docs/work-log.md Phase 35).
    horizon_breakdown_.clear();
    double running = 0.0;
    for (int t = 0; t < N_; ++t) addNodeCostBreakdown(t, horizon_breakdown_);
    for (const auto& kv : horizon_breakdown_) running += kv.second;
    horizon_breakdown_["terminal"] = computeTotalCost(xbar_, ubar_, x_ref_, u_ref_) - running;
}

// Multi-iteration solve function (main interface)
bool iLQR::solve(const Eigen::VectorXd& x0,
                 const std::vector<Eigen::VectorXd>& x_ref,
                 const std::vector<Eigen::VectorXd>& u_ref,
                 const std::vector<Eigen::Vector3d>& height_ref,
                 double& cost_out) {
    if (x_ref.size() != (size_t)(N_ + 1) || u_ref.size() != (size_t)N_ || height_ref.size() != (size_t)(N_ + 1)) {
        std::cerr << "Reference size mismatch: x_ref=" << x_ref.size()
                  << " expected=" << N_ + 1 << ", u_ref=" << u_ref.size()
                  << " expected=" << N_ << ", height_ref=" << height_ref.size()
                  << " expected=" << N_ + 1 << std::endl;
        return false;
    }
    
    // Store height reference
    height_ref_ = height_ref;

    // Balance support anchors must exist before ANY cost evaluation; refreshed every iteration
    // below (after the nominal rollout) and then held fixed for that iteration.
    xbar_[0] = x0;
    updatePlantedFeet(x0);
    updatePlacementOffset(x0);
    updateSupportAnchors();

#ifdef ENABLE_PROFILING
    auto t_cost_start = std::chrono::steady_clock::now();
#endif
    double current_cost = computeTotalCost(xbar_, ubar_, x_ref, u_ref);
#ifdef ENABLE_PROFILING
    auto t_cost_end = std::chrono::steady_clock::now();
    prof_data["iLQR_computeCost"].times.push_back(
        std::chrono::duration<double, std::milli>(t_cost_end - t_cost_start).count());
#endif

    // Did any iteration of this solve() call actually accept an improving step?
    // If this stays false, reg_lambda_ is reset below so the NEXT stepOnce() call
    // (new measured state) gets a genuinely fresh attempt instead of permanently
    // inheriting a maxed-out lambda from a step that made zero progress.
    // NOTE: this drives ONLY the reg_lambda_ reset bookkeeping below -- it is deliberately
    // NOT the success/failure signal returned to the caller (see `hard_failure` and the
    // return statement at the bottom of this function, and docs/work-log.md Phase 17 for why).
    bool made_progress = false;
    // Set only on a genuine failure: an exception, or the cost blowing past a sane bound.
    // A call that simply finds no strictly-improving step (common once the trajectory is
    // already at/near its local optimum, e.g. steady-state standing) is NOT a hard failure --
    // the existing xbar_/ubar_ is left exactly as good as it was when this call started, since
    // iLQR's line search never accepts a worsening step. Conflating "nothing to improve" with
    // "solver failed" (the previous behavior) caused MPC to discard a perfectly good, converged
    // trajectory and fall back to open-loop gravity compensation on every such iteration.
    bool hard_failure = false;

    // Each MPC step starts from a fresh, small regularization (docs/work-log.md Phase 35).
    // Carried over, lambda rose x10 after every accepted step with a poor actual/expected ratio
    // and was only reset when a solve made no progress at all, so it ratcheted to reg_max_:
    // every step became microscopic and the relative-change test below stopped the solve after
    // one iteration, while the plan drifted into a predicted fall.
    if (reset_regularization_) reg_lambda_ = reg_min_;
    stats_ = SolveStats{};
    if (warm_start_feedback_ && warm_pred_valid_) warmStartClosedLoop(x0, x_ref, u_ref);
    for (int iter = 0; iter < max_iterations_; ++iter) {
        ++stats_.iterations;
        double previous_cost = current_cost;
        try {
            // Set current initial state
            xbar_[0] = x0;

            // Forward rollout using current nominal controls
#ifdef ENABLE_PROFILING
            {
                auto prof_start = std::chrono::steady_clock::now();
                forwardRolloutNominal();
                auto prof_end = std::chrono::steady_clock::now();
                prof_data["iLQR_forwardRollout"].times.push_back(
                    std::chrono::duration<double, std::milli>(prof_end - prof_start).count());
            }
#else
            forwardRolloutNominal();
#endif
            // Freeze this iteration's balance support anchor (value, line search and gradient
            // all score against it). The baseline cost is recomputed inside the line search, so
            // re-anchoring between iterations never mixes anchors within one comparison.
            updateSupportAnchors();
            // Re-baseline on the freshly rolled-out nominal under this iteration's anchor, so the
            // trust-region ratio and convergence test below compare like with like.
            previous_cost = computeTotalCost(xbar_, ubar_, x_ref, u_ref);
            current_cost = previous_cost;
            if (iter == 0) stats_.cost_warm = previous_cost;

            // Linearize dynamics & cost
#ifdef ENABLE_PROFILING
            {
                auto prof_start = std::chrono::steady_clock::now();
                computeLinearization();
                auto prof_end = std::chrono::steady_clock::now();
                prof_data["iLQR_linearization"].times.push_back(
                    std::chrono::duration<double, std::milli>(prof_end - prof_start).count());
            }
#else
            computeLinearization();
#endif

#ifdef ENABLE_PROFILING
            {
                auto prof_start = std::chrono::steady_clock::now();
                computeCostQuadratics(x_ref, u_ref);
                auto prof_end = std::chrono::steady_clock::now();
                prof_data["iLQR_costQuadratics"].times.push_back(
                    std::chrono::duration<double, std::milli>(prof_end - prof_start).count());
            }
#else
            computeCostQuadratics(x_ref, u_ref);
#endif

            // Backward pass for gains
#ifdef ENABLE_PROFILING
            {
                auto prof_start = std::chrono::steady_clock::now();
                backwardPass();
                auto prof_end = std::chrono::steady_clock::now();
                prof_data["iLQR_backwardPass"].times.push_back(
                    std::chrono::duration<double, std::milli>(prof_end - prof_start).count());
            }
#else
            backwardPass();
#endif

            // Forward line search to improve trajectory
            double new_cost;
            bool improved;
#ifdef ENABLE_PROFILING
            {
                auto prof_start = std::chrono::steady_clock::now();
                improved = forwardPassLineSearch(x0, x_ref, u_ref, new_cost);
                auto prof_end = std::chrono::steady_clock::now();
                prof_data["iLQR_lineSearch"].times.push_back(
                    std::chrono::duration<double, std::milli>(prof_end - prof_start).count());
            }
#else
            improved = forwardPassLineSearch(x0, x_ref, u_ref, new_cost);
#endif
            
            if (!improved) {
                // Experiment 1: Lambda scaling - ceiling is the user-configurable reg_max_
                // (was hardcoded to a literal 100.0, decoupled from the YAML `reg_max` setting
                // that everything else in this function respects — see trust-region branch below).
                reg_lambda_ = std::min(reg_lambda_ * 10.0, reg_max_);
                if (reg_lambda_ >= reg_max_) {
                    break;  // Maxed out regularization, give up
                }
#ifdef ENABLE_PROFILING
                {
                    auto prof_start = std::chrono::steady_clock::now();
                    backwardPass();
                    auto prof_end = std::chrono::steady_clock::now();
                    prof_data["iLQR_backwardPass"].times.push_back(
                        std::chrono::duration<double, std::milli>(prof_end - prof_start).count());
                }
                {
                    auto prof_start = std::chrono::steady_clock::now();
                    improved = forwardPassLineSearch(x0, x_ref, u_ref, new_cost);
                    auto prof_end = std::chrono::steady_clock::now();
                    prof_data["iLQR_lineSearch"].times.push_back(
                        std::chrono::duration<double, std::milli>(prof_end - prof_start).count());
                }
#else
                backwardPass();
                improved = forwardPassLineSearch(x0, x_ref, u_ref, new_cost);
#endif
                if (!improved) {
                    if (iter > 1) break; // give up after a couple failed attempts
                    continue;
                }
            } else {
                // SUCCESS: Ratio-based lambda adaptation (Trust Region)
                double actual_red = previous_cost - new_cost;
                double expected_red = -(dV_(0) + dV_(1));  // From backward pass
                
                // Only adapt if expected reduction is significant
                if (std::abs(expected_red) > 1e-10) {
                    double ratio = actual_red / expected_red;
                    
                    // Trust region: adapt lambda based on model quality
                    if (ratio > trust_region_good_) {
                        // Model is GOOD → decrease regularization (faster Newton)
                        reg_lambda_ = std::max(reg_lambda_ / reg_decrease_factor_, reg_min_);
                    } else if (ratio < trust_region_poor_) {
                        // Model is POOR → increase regularization (safer gradient)
                        reg_lambda_ = std::min(reg_lambda_ * reg_increase_factor_, reg_max_);
                    }
                    // else: trust_region_poor <= ratio <= trust_region_good → keep lambda unchanged
                } else {
                    // Fallback:  expected reduction too small, decrease lambda
                    reg_lambda_ = std::max(reg_lambda_ / 2.0, reg_min_);
                }
            }
            made_progress = true;  // an improving step was accepted this iteration
            current_cost = new_cost;
        } catch (const std::exception& e) {
            std::cerr << "iLQR solve exception: " << e.what() << std::endl;
            hard_failure = true;
            break;
        }


        // Experiment 4: Relative convergence (scale-independent)
        double delta = std::abs(current_cost - previous_cost);
        double relative_delta = delta / std::max(1.0, std::abs(previous_cost));

        if (relative_delta < tolerance_ || delta < convergence_threshold_) {
            break;  // Converged
        }
        if (current_cost > 1e6) {
            hard_failure = true;
            break;
        }
    }

    cost_out = current_cost;
    stats_.cost_final = current_cost;
    stats_.lambda_final = reg_lambda_;

    if (!made_progress) {
        // This call never accepted an improving step (line search failed at every attempt,
        // possibly after regularization saturated at reg_max_). Reset for next time rather
        // than leaving reg_lambda_ pinned at its ceiling forever — previously nothing ever
        // reset it, so every subsequent MPC step re-entered this function already maxed out,
        // failed on the very first iteration, and produced frozen (bit-identical) control
        // indefinitely. Resetting here gives the next measured state a genuine fresh attempt.
        reg_lambda_ = reg_min_;
    }

    // Refresh the per-term breakdown for the step actually applied (xbar_[0]/ubar_[0]),
    // whether or not this call made progress — most useful exactly when it didn't.
    computeCostBreakdown();

    // Success means "this call ends with a finite, sane-magnitude trajectory" -- not "this call
    // found a strictly improving step." MPC::stepOnce()'s gravity-compensation fallback is meant
    // for genuine solver failure (an exception, or the cost blowing up), not for the ordinary,
    // desirable case of a call landing at/already-at a local optimum with nothing left to improve.
    bool success = !hard_failure && std::isfinite(current_cost) && current_cost < 1e6;
    return success;
}

void iLQR::addHeightCostDerivatives(int t, double goal_z) {
    const double w_height = robot_.getHeightWeight();
    
    // Use symbolic derivatives (fast and exact!)
    Eigen::VectorXd grad_height = derivatives_.HeightGrad(xbar_[t], goal_z, w_height);
    Eigen::MatrixXd hess_height = derivatives_.HeightHess(xbar_[t], goal_z, w_height);
    
    // Add to cost quadratics
    lx_[t] += grad_height;
    lxx_[t] += hess_height;
}

// Velocity Cost Derivatives — 2D world-frame base xy velocity, zero target (DeepMind "Velocity")
void iLQR::addVelocityCostDerivatives(int t) {
    const double w_vel = robot_.getVelocityWeight();
    
    // Skip if weight is zero (disabled)
    if (w_vel <= 0.0) return;
    
    try {
        // No reference needed — residual is raw base v_xy
        Eigen::VectorXd grad_vel = derivatives_.VelocityGrad(xbar_[t], w_vel);
        Eigen::MatrixXd hess_vel = derivatives_.VelocityHess(xbar_[t], w_vel);
        
        // Add to cost quadratics
        lx_[t] += grad_vel;
        lxx_[t] += hess_vel;
        
    } catch (const std::exception& e) {
        std::cerr << "Warning: Velocity cost error at t=" << t << ": " << e.what() << std::endl;
    }
}

void iLQR::addJointVelCostDerivatives(int t) {
    const double w = robot_.getJointVelWeight();
    if (w <= 0.0) return;
    
    try {
        Eigen::VectorXd grad = derivatives_.JointVelGrad(xbar_[t], w);
        Eigen::MatrixXd hess = derivatives_.JointVelHess(xbar_[t], w);
        
        lx_[t] += grad;
        lxx_[t] += hess;
    } catch (const std::exception& e) {
        std::cerr << "Warning: Joint vel cost error at t=" << t << ": " << e.what() << std::endl;
    }
}

void iLQR::addUprightCostDerivatives(int t) {
    const double w_upright = robot_.getUprightWeight();
    if (w_upright <= 0.0) return;
    
    // Compute upright cost derivatives
    Eigen::VectorXd grad_upright = derivatives_.UprightGrad(xbar_[t], w_upright);
    Eigen::MatrixXd hess_upright = derivatives_.UprightHess(xbar_[t], w_upright);
    
    // Add to cost quadratics
    lx_[t] += grad_upright;
    lxx_[t] += hess_upright;
}

void iLQR::addBalanceCostDerivatives(int t) {
    const double w_balance = robot_.getBalanceWeight();
    if (w_balance <= 0.0) return;
    
    // Standing factor S: gates balance cost (DeepMind walk.cc formula)
    double S = computeSfactor(xbar_[t](2));     // x[2] = base z in MuJoCo state
    if (S <= 0.0) return;                       // crouching — zero contribution

    // Capture point: com_xy + omega_0 * base_vel_xy (world frame, MuJoCo x[nq+0/1])
    Eigen::Vector3d p_com = robot_.computeCoM(xbar_[t]);
    Eigen::Vector2d p_cp = computeCapturePoint(xbar_[t], p_com, robot_.nq(),
                                                derivatives_.getBalanceTimeConstant());

    // Target on the FROZEN support anchor -- the same one computeTotalCost() scores against
    // (see balanceTarget()/updateSupportAnchors()). With the anchor fixed, the symbolic gradient
    // (which treats pcp as a constant parameter) is the true gradient of the cost value.
    Eigen::Vector2d pcp;
    if (!balanceTarget(t, p_cp, pcp)) return;   // no stance foot at this node (aerial phase)

    // Effective weight absorbs S^2 since residual = S*(CP-PCP) and norm is applied to residual
    // d/dx[w * rho(S*r)]  ≈  d/dx[(S^2 * w) * rho(r)]  at the linearization point
    double effective_weight = w_balance * S * S;
    
    Eigen::VectorXd grad_balance = derivatives_.BalanceGrad(xbar_[t], pcp, effective_weight);
    Eigen::MatrixXd hess_balance = derivatives_.BalanceHess(xbar_[t], pcp, effective_weight);
    
    lx_[t] += grad_balance;
    lxx_[t] += hess_balance;
}

void iLQR::addPelvisFeetCostDerivatives(int t) {
    const double w = robot_.getPelvisFeetWeight();
    if (w <= 0.0) return;
    Eigen::VectorXd grad = derivatives_.PelvisFeetGrad(xbar_[t], w);
    Eigen::MatrixXd hess = derivatives_.PelvisFeetHess(xbar_[t], w);
    lx_[t] += grad;
    lxx_[t] += hess;
}

void iLQR::addWalkCostDerivatives(int t) {
    const double w = robot_.getWalkWeight();
    if (w == 0.0) return;
    double S = computeSfactor(xbar_[t](2));
    if (S <= 0.0) return;
    Eigen::VectorXd grad = derivatives_.WalkGrad(xbar_[t], w, S, robot_.getSpeedGoal());
    Eigen::MatrixXd hess = derivatives_.WalkHess(xbar_[t], w, S, robot_.getSpeedGoal());
    lx_[t]  += grad;
    lxx_[t] += hess;
}