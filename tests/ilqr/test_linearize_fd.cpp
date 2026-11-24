// Unit test for RobotUtils::linearizeDynamicsFD (src/ilqr/robot_utils.cpp).
//
// Background (see docs/work-log.md): the previous implementation handed MuJoCo's
// mjd_transitionFD a buffer sized (nq+nv) x (nq+nv) and read the result back at that size.
// MuJoCo's own documented contract for mjd_transitionFD is a *tangent-space* Jacobian sized
// (2*nv+na) x (2*nv+na), which differs from (nq+nv) x (nq+nv) whenever a floating-base
// quaternion joint is present (nq != nv). Reading the tangent-space output back at the wrong
// size silently misaligns every column past the first.
//
// This test builds both:
//   (a) the codebase's own manual-FD A/B (raw nq+nv embedding), via RobotUtils::linearizeDynamicsFD
//   (b) MuJoCo's native mjd_transitionFD output (tangent-space, 2*nv+na embedding), computed
//       directly against the same model/state/control
// and checks that they agree on the sub-block that is unambiguous between the two conventions:
// every joint except the floating base (all hinge joints here have qpos_index == dof_index + 1,
// a constant offset, since the single free joint consumes 7 qpos / 6 dof).
//
// It also asserts the output dimensions are exactly (nq+nv) x (nq+nv) / (nq+nv) x nu, as a
// regression guard against ever reintroducing the size mismatch.

#include "ilqr/robot_utils.hpp"
#include <mujoco/mujoco.h>
#include <Eigen/Dense>
#include <iostream>
#include <vector>
#include <cmath>
#include <cstdlib>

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

}  // namespace

int main() {
    const std::string model_path = "robots/h1_description/mjcf/scene.xml";
    const double eps = 1e-6;

    // --- (a) RobotUtils's own manual-FD path ---------------------------------------------
    RobotUtils robot;
    if (!robot.loadModel(model_path)) {
        std::cerr << "Failed to load model at " << model_path
                  << " (run this test from the repo root)" << std::endl;
        return 1;
    }
    robot.setFiniteDiffParams(eps, /*fd_mode=*/0);  // forward differences

    const int nq = robot.nq();
    const int nv = robot.nv();
    const int nx = robot.nx();
    const int nu = robot.nu();

    expectTrue(nx == nq + nv, "RobotUtils::nx() == nq + nv");

    // Lift the robot well clear of the ground so no contacts are active. Contact/friction-cone
    // solver iterations are themselves a source of O(1e-3) FD noise independent of this bug (the
    // solver is iterative, not exact) -- this test is about the dimension/embedding logic, so we
    // isolate it from that separate, well-known source of noise by comparing on unconstrained
    // (airborne) dynamics, where both FD paths should agree far more tightly.
    Eigen::VectorXd x(nx);
    x.head(nq) = Eigen::Map<const Eigen::VectorXd>(robot.data()->qpos, nq);
    x(2) += 2.0;  // qpos(2) = floating-base z
    x.tail(nv) = Eigen::VectorXd::Zero(nv);
    Eigen::VectorXd u = Eigen::VectorXd::Zero(nu);

    Eigen::MatrixXd A_manual, B_manual;
    robot.linearizeDynamicsFD(x, u, A_manual, B_manual, eps);

    expectTrue(A_manual.rows() == nx && A_manual.cols() == nx,
               "manual-FD A is (nq+nv) x (nq+nv) = " + std::to_string(nx) + "x" + std::to_string(nx));
    expectTrue(B_manual.rows() == nx && B_manual.cols() == nu,
               "manual-FD B is (nq+nv) x nu = " + std::to_string(nx) + "x" + std::to_string(nu));

    // --- (b) MuJoCo's native mjd_transitionFD, direct call -------------------------------
    mjModel* model = robot.model();
    const int na = model->na;
    const int ns = 2 * nv + na;  // MuJoCo's documented tangent-space state size

    expectTrue(ns == nx - 1, "sanity: this model's tangent size is (nq+nv)-1 (single free joint)");

    mjData* d = mj_makeData(model);
    Eigen::Map<Eigen::VectorXd>(d->qpos, nq) = x.head(nq);
    Eigen::Map<Eigen::VectorXd>(d->qvel, nv) = x.tail(nv);
    for (int i = 0; i < nu; ++i) d->ctrl[i] = u(i);
    mj_forward(model, d);

    std::vector<double> A_flat(ns * ns), B_flat(ns * nu);
    mjd_transitionFD(model, d, eps, /*flg_centered=*/0, A_flat.data(), B_flat.data(), nullptr, nullptr);
    // NOTE: MuJoCo writes these buffers row-major (confirmed empirically against numpy's default
    // C-order buffers, which round-trip correctly through the Python bindings) -- NOT column-major
    // as the pre-fix linearizeDynamicsFD's comment assumed. Read with an explicit RowMajor map.
    using RowMajorXd = Eigen::Matrix<double, Eigen::Dynamic, Eigen::Dynamic, Eigen::RowMajor>;
    Eigen::MatrixXd A_native = Eigen::Map<RowMajorXd>(A_flat.data(), ns, ns);
    Eigen::MatrixXd B_native = Eigen::Map<RowMajorXd>(B_flat.data(), ns, nu);
    mj_deleteData(d);

    // --- Compare the hinge-joint / velocity sub-block (constant offset of 1 between the two
    // conventions here, since this model's single free joint consumes 7 qpos / 6 dof) --------
    // tangent index t in [6, ns-1)  <->  raw index (t+1) in [7, nx-1)
    const int offset = nq - nv;  // 1 for this model
    expectTrue(offset == 1, "this model's nq - nv == 1 (single floating-base free joint)");

    const int nv_floating_rot = 6;      // floating-base tangent DOFs (3 trans + 3 rot)
    const int t_lo = nv_floating_rot;   // first tangent index past the free joint (=6)
    double maxAbsDiffA = 0.0, maxAbsDiffB = 0.0;
    int argA_i = -1, argA_j = -1, argB_i = -1, argB_j = -1;
    for (int ti = t_lo; ti < ns; ++ti) {
        for (int tj = t_lo; tj < ns; ++tj) {
            double diff = std::abs(A_manual(ti + offset, tj + offset) - A_native(ti, tj));
            if (diff > maxAbsDiffA) { maxAbsDiffA = diff; argA_i = ti; argA_j = tj; }
        }
        for (int j = 0; j < nu; ++j) {
            double diff = std::abs(B_manual(ti + offset, j) - B_native(ti, j));
            if (diff > maxAbsDiffB) { maxAbsDiffB = diff; argB_i = ti; argB_j = j; }
        }
    }

    std::cout << "max |A_manual - A_native| on comparable sub-block: " << maxAbsDiffA
              << " at tangent (" << argA_i << "," << argA_j << ")"
              << " raw manual=" << A_manual(argA_i + offset, argA_j + offset)
              << " native=" << A_native(argA_i, argA_j) << std::endl;
    std::cout << "max |B_manual - B_native| on comparable sub-block: " << maxAbsDiffB
              << " at tangent row " << argB_i << " col " << argB_j
              << " raw manual=" << B_manual(argB_i + offset, argB_j)
              << " native=" << B_native(argB_i, argB_j) << std::endl;

    // Forward-difference noise floor for eps=1e-6 double precision; both paths use the same
    // eps and the same underlying dynamics, so they should agree far tighter than this.
    const double tol = 1e-3;
    expectTrue(maxAbsDiffA < tol, "A sub-block matches MuJoCo's native mjd_transitionFD (tol=" + std::to_string(tol) + ")");
    expectTrue(maxAbsDiffB < tol, "B sub-block matches MuJoCo's native mjd_transitionFD (tol=" + std::to_string(tol) + ")");

    // --- (c) Configured fd_tolerance is actually honored (docs/work-log.md Phase 30) --------
    // linearizeDynamicsFD's `eps` parameter used to default to 1e-5, so the configured
    // fd_tolerance_ was never used by the iLQR call site (which passes no eps). With no explicit
    // eps, the result must now equal an explicit call with the configured value, and differ
    // from a call with a different epsilon.
    {
        const double eps_cfg = 1e-4;
        robot.setFiniteDiffParams(eps_cfg, /*fd_mode=*/0);
        Eigen::MatrixXd A_default, B_default, A_explicit, B_explicit, A_other, B_other;
        robot.linearizeDynamicsFD(x, u, A_default, B_default);            // no eps -> configured
        robot.linearizeDynamicsFD(x, u, A_explicit, B_explicit, eps_cfg);
        robot.linearizeDynamicsFD(x, u, A_other, B_other, 1e-5);
        expectTrue((A_default - A_explicit).cwiseAbs().maxCoeff() == 0.0 &&
                   (B_default - B_explicit).cwiseAbs().maxCoeff() == 0.0,
                   "linearizeDynamicsFD with no eps uses the configured fd_tolerance");
        expectTrue((A_default - A_other).cwiseAbs().maxCoeff() > 0.0,
                   "configured fd_tolerance changes the result vs a different eps (not ignored)");
        robot.setFiniteDiffParams(eps, /*fd_mode=*/0);
    }

    // --- (d) computeGravComp maps each actuator to its own DOF (ac6c8e8 / Phase 30) ----------
    // main/humanoid_mpc.cpp's failure fallback now calls this instead of indexing qfrc_bias[i+6].
    {
        const mjModel* m = robot.model();
        Eigen::VectorXd x_stand(nx);
        x_stand.head(nq) = Eigen::Map<const Eigen::VectorXd>(m->qpos0, nq);
        x_stand(2) = 1.0;
        x_stand(nq + 6) = 0.3;  // nonzero joint velocity so Coriolis terms are nonzero too
        x_stand.tail(nv - 7).setConstant(0.1);
        robot.setState(x_stand);
        Eigen::VectorXd ugrav;
        robot.computeGravComp(ugrav);
        expectTrue(ugrav.size() == nu, "computeGravComp returns nu entries");
        double max_err = 0.0;
        for (int i = 0; i < nu; ++i) {
            int dof = m->jnt_dofadr[m->actuator_trnid[2 * i]];
            max_err = std::max(max_err, std::abs(ugrav(i) - robot.data()->qfrc_bias[dof]));
        }
        expectTrue(max_err == 0.0, "computeGravComp(i) == qfrc_bias[jnt_dofadr[actuator_trnid[i]]]");
    }

    if (g_failures > 0) {
        std::cerr << g_failures << " check(s) failed." << std::endl;
        return 1;
    }
    std::cout << "All checks passed." << std::endl;
    return 0;
}
