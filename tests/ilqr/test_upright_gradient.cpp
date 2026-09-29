// Verifies symDerivatives::UprightGrad against a finite-difference reference computed directly
// from the numeric cost formula (ilqr::uprightCost + the torso-z-axis residual), at a state with
// a genuinely tilted quaternion (not near-identity, where an orientation gradient bug would be
// numerically invisible). See docs/work-log.md Phase 19 for why this matters: UprightGrad
// converts its input from MuJoCo's [qw,qx,qy,qz] quaternion convention to Pinocchio's
// [qx,qy,qz,qw] before differentiating, but returns the resulting gradient vector as-is, with no
// reverse permutation -- suspected to scramble the quaternion block (indices 3-6) of every
// orientation-dependent cost gradient (Height, Upright, Balance, PelvisFeet, Walk).

#include "ilqr/derivatives.hpp"
#include "ilqr/cost.hpp"
#include "ilqr/norm.hpp"
#include <Eigen/Dense>
#include <Eigen/Geometry>
#include <iostream>
#include <cmath>

namespace {

int g_failures = 0;

void expectTrue(bool cond, const std::string& msg) {
    if (!cond) {
        std::cerr << "[FAIL] " << msg << std::endl;
        ++g_failures;
    } else {
        std::cout << "[PASS] " << msg << std::endl;
    }
}

// Mirrors ilqr.cpp's computeTorsoZAxis (a private inline helper there) -- same formula, since
// this is just the standard quaternion-to-z-axis rotation.
Eigen::Vector3d torsoZAxis(const Eigen::VectorXd& x) {
    double qw = x(3), qx = x(4), qy = x(5), qz = x(6);
    return Eigen::Vector3d(2.0 * (qx * qz + qw * qy),
                            2.0 * (qy * qz - qw * qx),
                            1.0 - 2.0 * (qx * qx + qy * qy));
}

double uprightCostAt(const Eigen::VectorXd& x, double weight, const ilqr::NormParams& norm) {
    Eigen::Vector3d residual = torsoZAxis(x) - Eigen::Vector3d(0, 0, 1);
    return ilqr::uprightCost(residual, weight, norm);
}

}  // namespace

int main() {
    const std::string urdf_path = "robots/h1_description/urdf/h1.urdf";
    derivatives::symDerivatives derivatives(urdf_path, /*floating_base=*/true);

    const int nq = 26, nv = 25, nx = nq + nv;
    const double weight = 20.0;
    ilqr::NormParams norm{ilqr::NormType::Quadratic, 0.0, 1.0};

    // A genuinely tilted state: 15 degrees about the world X axis (MuJoCo quat = [qw,qx,qy,qz]),
    // all joint angles at a plausible standing pose (zero), nonzero base velocity.
    Eigen::VectorXd x = Eigen::VectorXd::Zero(nx);
    x(2) = 1.0;  // z height
    double angle = 15.0 * M_PI / 180.0;
    Eigen::Quaterniond q(Eigen::AngleAxisd(angle, Eigen::Vector3d::UnitX()));
    x(3) = q.w(); x(4) = q.x(); x(5) = q.y(); x(6) = q.z();  // MuJoCo order [qw,qx,qy,qz]
    x(nq + 0) = 0.3;  // base linear velocity x
    x(nq + 1) = -0.2; // base linear velocity y

    Eigen::VectorXd grad_analytic = derivatives.UprightGrad(x, weight);
    expectTrue(grad_analytic.size() == nx, "UprightGrad returns a full-size (nq+nv) gradient");

    const double eps = 1e-6;
    Eigen::VectorXd grad_numeric(nx);
    for (int i = 0; i < nx; ++i) {
        Eigen::VectorXd xp = x, xm = x;
        xp(i) += eps;
        xm(i) -= eps;
        grad_numeric(i) = (uprightCostAt(xp, weight, norm) - uprightCostAt(xm, weight, norm)) / (2.0 * eps);
    }

    double max_diff_quat = 0.0, max_diff_nonquat = 0.0;
    for (int i = 0; i < nx; ++i) {
        double diff = std::abs(grad_analytic(i) - grad_numeric(i));
        if (i >= 3 && i <= 6) max_diff_quat = std::max(max_diff_quat, diff);
        else max_diff_nonquat = std::max(max_diff_nonquat, diff);
    }
    std::cout << "max |analytic - numeric| in quaternion block (indices 3-6): " << max_diff_quat << std::endl;
    std::cout << "max |analytic - numeric| outside quaternion block: " << max_diff_nonquat << std::endl;

    // Regression guard for the Phase 19 bug (see docs/work-log.md): UprightGrad's quaternion-block
    // output must match a direct finite-difference reference on the raw MuJoCo state, at a state
    // with a genuinely non-trivial tilt (15 degrees) where the bug's ~10-magnitude error would be
    // impossible to miss -- pre-fix, this failed with max_diff_quat ~= 10.6.
    const double tol = 1e-3;
    expectTrue(max_diff_nonquat < tol, "non-quaternion gradient entries match numeric FD");
    expectTrue(max_diff_quat < tol, "quaternion-block gradient matches numeric FD (Phase 19 regression guard)");

    if (g_failures > 0) {
        std::cerr << g_failures << " check(s) failed." << std::endl;
        return 1;
    }
    std::cout << "All checks passed." << std::endl;
    return 0;
}
