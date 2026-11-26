#pragma once

#include <pinocchio/fwd.hpp>
#include <pinocchio/multibody/model.hpp>
#include <pinocchio/multibody/data.hpp>
#include <pinocchio/autodiff/casadi.hpp>
#include <casadi/casadi.hpp>
#include <Eigen/Dense>
#include <string>
#include <map>

// Forward declare NormParams to avoid circular dependency
namespace ilqr {
    enum class NormType;
    struct NormParams;
}

namespace derivatives {

/**
 * @brief Convert MuJoCo state to Pinocchio-compatible state (fixes quaternion ordering)
 * @param mujoco_state State vector from MuJoCo [q, v] with quaternion [qw,qx,qy,qz]
 * @param nq Number of position DOF (to locate quaternion)
 * @return Pinocchio-compatible state with quaternion [qx,qy,qz,qw]
 */
Eigen::VectorXd convertMuJoCoToPinocchio(const Eigen::VectorXd& mujoco_state, int nq);

/**
 * @brief Efficient end-effector derivatives using Pinocchio-CasADi symbolic differentiation
 */
class symDerivatives {
public:
    /**
     * @brief Initialize with robot model
     * @param urdf_path Path to URDF model
     * @param floating_base Use floating base model
     */
    symDerivatives(const std::string& urdf_path, bool floating_base = true);

    /**
     * @brief Compute height (torso z) cost gradient (cached, fast evaluation)
     * @param x Full state vector [q, v]
     * @param goal_z Target torso z height
     * @param weight Cost weight
     * @return Gradient vector w.r.t. full state [q, v]
     */
    Eigen::VectorXd HeightGrad(const Eigen::VectorXd& x,
                               double goal_z,
                               double weight = 1.0);

    /**
     * @brief Compute height (torso z) cost hessian (cached, fast evaluation)
     * @param x Full state vector [q, v]
     * @param goal_z Target torso z height
     * @param weight Cost weight
     * @return Hessian matrix w.r.t. full state [q, v]
     */
    Eigen::MatrixXd HeightHess(const Eigen::VectorXd& x,
                               double goal_z,
                               double weight = 1.0);

    /**
     * @brief Compute CoM xy velocity cost gradient (2D, zero target, DeepMind "Velocity")
     * @param x Full state vector [q, v]
     * @param weight Cost weight
     * @return Gradient vector w.r.t. full state [q, v]
     */
    Eigen::VectorXd VelocityGrad(const Eigen::VectorXd& x,
                               double weight = 1.0);

    /**
     * @brief Compute CoM xy velocity cost hessian (2D, zero target, DeepMind "Velocity")
     * @param x Full state vector [q, v]
     * @param weight Cost weight
     * @return Hessian matrix w.r.t. full state [q, v]
     */
    Eigen::MatrixXd VelocityHess(const Eigen::VectorXd& x,
                               double weight = 1.0);
    /**
     * @brief Compute joint velocity cost gradient (21D, zero target, DeepMind \"Joint Vel.\")
     * @param x Full state vector [q, v]
     * @param weight Cost weight
     * @return Gradient vector w.r.t. full state [q, v]
     */
    Eigen::VectorXd JointVelGrad(const Eigen::VectorXd& x, double weight);

    /**
     * @brief Compute joint velocity cost hessian (21D, zero target, DeepMind \"Joint Vel.\")
     * @param x Full state vector [q, v]
     * @param weight Cost weight
     * @return Hessian matrix w.r.t. full state [q, v]
     */
    Eigen::MatrixXd JointVelHess(const Eigen::VectorXd& x, double weight);
    Eigen::VectorXd UprightGrad(const Eigen::VectorXd& x, 
                                double w_upright);

    Eigen::MatrixXd UprightHess(const Eigen::VectorXd& x, 
                                double w_upright);

    /**
     * @brief Compute balance cost gradient using capture point (cached, fast evaluation)
     * @param x Full state vector [q, v]
     * @param p_support Support center position [x, y]
     * @param w_balance Balance cost weight
     * @return Gradient vector w.r.t. full state [q, v]
     */
    Eigen::VectorXd BalanceGrad(const Eigen::VectorXd& x,
                                const Eigen::Vector2d& p_support,
                                double w_balance);

    /**
     * @brief Compute balance cost hessian using capture point (cached, fast evaluation)
     * @param x Full state vector [q, v]
     * @param p_support Support center position [x, y]
     * @param w_balance Balance cost weight
     * @return Hessian matrix w.r.t. full state [q, v]
     */
    Eigen::MatrixXd BalanceHess(const Eigen::VectorXd& x,
                                const Eigen::Vector2d& p_support,
                                double w_balance);

    /**
     * @brief Get configuration DOF
     */
    int nq() const { return model_.nq; }

    /**
     * @brief Set gravity magnitude for balance cost computation
     * @param g Gravity magnitude (m/s^2)
     */
    void setGravity(double g) { gravity_ = g; }

    /**
     * @brief Get current gravity magnitude
     */
    double getGravity() const { return gravity_; }
    
    /**
     * @brief Set balance time constant (omega_0) for capture point computation
     * @param omega Balance time constant (s). DeepMind: 0.2s for stand, 0.3s for walk
     */
    void setBalanceTimeConstant(double omega) { omega_0_ = omega; }

    /**
     * @brief Get current balance time constant
     */
    double getBalanceTimeConstant() const { return omega_0_; }
    
    /**
     * @brief Set norm parameters for all cost terms
     * @param norm_params Map of cost term names to their norm configurations
     */
    void setNormParams(const std::map<std::string, ilqr::NormParams>& norm_params);

    /**
     * @brief Set body names for the Pelvis/Feet cost (robot-agnostic, read from config).
     * @param pelvis  Pelvis body name (z-position reference), e.g. "pelvis"
     * @param foot_r  Right foot body name, e.g. "foot_right"
     * @param foot_l  Left foot body name,  e.g. "foot_left"
     */
    void setPelvisFeetBodyNames(const std::string& pelvis,
                                const std::string& foot_r,
                                const std::string& foot_l);

    Eigen::VectorXd PelvisFeetGrad(const Eigen::VectorXd& x, double w);
    Eigen::MatrixXd PelvisFeetHess(const Eigen::VectorXd& x, double w);

    /**
     * @brief Stance-foot anchoring cost w * rho(p_foot(x) - anchor), rho = "foot_anchor" norm.
     * p_foot is the world position of the foot body frame (same bodies as Pelvis/Feet, from
     * config); ee 0 = left, 1 = right. Gradient exact, Hessian Gauss-Newton. The anchor is a
     * plain numeric parameter (frozen by iLQR per iteration), so value and gradient agree.
     * See docs/work-log.md Phase 30 (plan Step D).
     */
    Eigen::VectorXd FootAnchorGrad(const Eigen::VectorXd& x, int ee, const Eigen::Vector3d& anchor, double w);
    Eigen::MatrixXd FootAnchorHess(const Eigen::VectorXd& x, int ee, const Eigen::Vector3d& anchor, double w);

    /**
     * @brief Swing-foot height (gait) cost w * rho(z_foot(x) - h), rho = "gait" norm.
     * z_foot is the world height of the same foot body frame as FootAnchor*; h is a numeric
     * per-node target (swing bump) supplied by iLQR. Gradient exact, Hessian Gauss-Newton.
     * See docs/work-log.md Phase 33.
     */
    Eigen::VectorXd FootHeightGrad(const Eigen::VectorXd& x, int ee, double h, double w);
    Eigen::MatrixXd FootHeightHess(const Eigen::VectorXd& x, int ee, double h, double w);
    /// Swing-foot horizontal tracking w * rho(p_foot_xy(x) - target), rho = "gait" norm.
    Eigen::VectorXd FootXYGrad(const Eigen::VectorXd& x, int ee, const Eigen::Vector2d& target, double w);
    Eigen::MatrixXd FootXYHess(const Eigen::VectorXd& x, int ee, const Eigen::Vector2d& target, double w);
    /// Soft landing (Phase 35): w * rho(v_foot_xy(x) - target), v_foot = world-frame velocity of the
    /// foot body origin = dp/dq * qdot(q, v) with MuJoCo's velocity convention (free-joint linear
    /// velocity in the world frame, angular in the body frame); rho = "gait" norm.
    Eigen::VectorXd FootVelGrad(const Eigen::VectorXd& x, int ee, const Eigen::Vector2d& target, double w);
    Eigen::MatrixXd FootVelHess(const Eigen::VectorXd& x, int ee, const Eigen::Vector2d& target, double w);

    /**
     * @brief Set body names for the Walk cost (4 forward-dir bodies + waist_lower for com_vel).
     * DeepMind walk.cc: com_vel = 0.5*(subtreelinvel(waist_lower) + framevelinvel(torso))
     * @param torso        Floating-base body, e.g. "torso"
     * @param pelvis       Pelvis body,  e.g. "pelvis"
     * @param foot_r       Right foot,   e.g. "foot_right"
     * @param foot_l       Left foot,    e.g. "foot_left"
     * @param waist_lower  Body whose subtree CoM vel is averaged with torso vel, e.g. "waist_lower"
     */
    void setWalkBodyNames(const std::string& torso,
                          const std::string& pelvis,
                          const std::string& foot_r,
                          const std::string& foot_l,
                          const std::string& waist_lower);

    // WalkGrad/Hess: S is the standing factor applied externally, speed_goal from config
    Eigen::VectorXd WalkGrad(const Eigen::VectorXd& x, double w, double S, double speed_goal);
    Eigen::MatrixXd WalkHess(const Eigen::VectorXd& x, double w, double S, double speed_goal);

    // Make data accessible to validation functions
    pinocchio::Model model_;
    pinocchio::Data data_;

private:
    // CasADi symbolic computation setup
    typedef ::casadi::SX ADScalar;
    pinocchio::ModelTpl<ADScalar> ad_model_;
    pinocchio::DataTpl<ADScalar> ad_data_;
    ::casadi::SX x_sym_;  // Full state [q, v]
    
    // Height cost functions (single instance)
    ::casadi::Function height_grad_fn_;     // Height gradient function
    ::casadi::Function height_hess_fn_;     // Height Hessian function
    bool height_functions_built_;
    
    // CoM velocity cost functions (single instance, separate from position)
    ::casadi::Function vel_grad_fn_;     // Velocity gradient function
    ::casadi::Function vel_hess_fn_;     // Velocity Hessian function
    bool vel_functions_built_;

    // Joint velocity cost functions (21 joint velocities, zero target)
    ::casadi::Function joint_vel_grad_fn_;
    ::casadi::Function joint_vel_hess_fn_;
    bool joint_vel_functions_built_;

    // Upright cost funtion
    ::casadi::Function upright_grad_fn_;
    ::casadi::Function upright_hess_fn_;
    bool upright_functions_built_;
    
    // Balance cost functions (capture point)
    ::casadi::Function balance_grad_fn_;
    ::casadi::Function balance_hess_fn_;
    bool balance_functions_built_;
    
    // Pelvis/Feet cost functions (body z-position alignment)
    ::casadi::Function pelvis_feet_grad_fn_;
    ::casadi::Function pelvis_feet_hess_fn_;
    bool pelvis_feet_functions_built_;
    std::string pf_pelvis_body_;  // e.g. "pelvis"
    std::string pf_foot_r_body_;  // e.g. "foot_right"
    std::string pf_foot_l_body_;  // e.g. "foot_left"

    // Stance-foot anchoring cost functions, one pair per foot (index 0 = left, 1 = right)
    ::casadi::Function foot_anchor_grad_fn_[2];
    ::casadi::Function foot_anchor_hess_fn_[2];
    bool foot_anchor_functions_built_ = false;
    ::casadi::Function foot_height_grad_fn_[2];
    ::casadi::Function foot_height_hess_fn_[2];
    bool foot_height_functions_built_ = false;
    ::casadi::Function foot_xy_grad_fn_[2];
    ::casadi::Function foot_xy_hess_fn_[2];
    ::casadi::Function foot_vel_grad_fn_[2];
    ::casadi::Function foot_vel_hess_fn_[2];

    // Walk cost functions (forward velocity toward speed_goal)
    ::casadi::Function walk_grad_fn_;
    ::casadi::Function walk_hess_fn_;
    bool walk_functions_built_;
    std::string walk_torso_body_;         // e.g. "torso"
    std::string walk_pelvis_body_;        // e.g. "pelvis"
    std::string walk_foot_r_body_;        // e.g. "foot_right"
    std::string walk_foot_l_body_;        // e.g. "foot_left"
    std::string walk_waist_lower_body_;   // e.g. "waist_lower" — for com_vel computation
    
    // State dimensions (cached for efficiency)
    int nx_;  // Full state size (nq + nv)
    
    // Gravity magnitude for balance cost (set from config)
    double gravity_;
    
    // Balance time constant (omega_0) for capture point prediction (set from config)
    // DeepMind: 0.2s for stand, 0.3s for walk
    double omega_0_;
    
    // Build all symbolic functions once in constructor
    void buildSymbolicFunctions();
    
    // Helper to build height functions (once)
    void buildHeightFunctions();
    
    // Helper to build CoM velocity functions (once, separate from position)
    void buildVelocityFunctions();

    // Helper to build joint velocity cost functions
    void buildJointVelFunctions();

    // Helper to build upright cost functions
    void buildUprightFunctions();
    
    // Helper to build balance cost functions (capture point)
    void buildBalanceFunctions();
    
    // Helper to build pelvis/feet cost functions
    void buildPelvisFeetFunctions();

    // Helper to build stance-foot anchoring cost functions (both feet)
    void buildFootAnchorFunctions();
    void buildFootHeightFunctions();

    // Helper to build walk cost functions
    void buildWalkFunctions();
    
    // Symbolic cost expression helpers 
    ::casadi::SX symHeight(const ::casadi::SX& target_z,
                           const ::casadi::SX& weight);
    
    ::casadi::SX symVelocity(const ::casadi::SX& weight);
    
    ::casadi::SX symJointVel(const ::casadi::SX& weight);
    
    ::casadi::SX symUpright(const ::casadi::SX& weight);
    
    ::casadi::SX symBalance(const ::casadi::SX& p_support,
                            const ::casadi::SX& weight);
    
    ::casadi::SX symPelvisFeet(const ::casadi::SX& weight);

    // Residual extraction helpers (for Gauss-Newton Hessians)
    ::casadi::SX symBalanceResidual(const ::casadi::SX& p_support);
    ::casadi::SX symPelvisFeetResidual();
    ::casadi::SX symWalkResidual(const ::casadi::SX& s_sym,
                                  const ::casadi::SX& speed_goal_sym);
    ::casadi::SX symWalk(const ::casadi::SX& weight,
                         const ::casadi::SX& s_sym,
                         const ::casadi::SX& speed_goal_sym);
                            
    // Norm parameters for each cost term
    std::map<std::string, ilqr::NormParams> norm_params_;
public:
    pinocchio::FrameIndex getFrameId(const std::string& frame_name);
};
} // namespace derivatives