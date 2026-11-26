// Unit tests for the multithreaded solver building blocks (docs/work-log.md Phase 35, Phase B).
//
// 1. ilqr::ThreadPool (include/ilqr/thread_pool.hpp): every index runs exactly once, worker ids
//    are in range, currentWorker() is -1 outside a parallelFor and on a 1-thread pool, the first
//    exception reaches the caller, and the pool is reusable.
// 2. RobotUtils with per-worker buffers (setNumWorkers): FD linearization, kinematics helpers and
//    rollouts computed on worker threads are BIT-IDENTICAL to the single-threaded results, for
//    states along the line-foot walking reference (contacts making and breaking).
//    The whole-solver check (cost derivatives + line search inside iLQR) is the end-to-end
//    script tests/regression/parallel/check_bit_identical.sh.
// Run from the repo root.

#include "ilqr/robot_utils.hpp"
#include "ilqr/thread_pool.hpp"
#include <Eigen/Dense>
#include <atomic>
#include <fstream>
#include <iostream>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

int g_failures = 0;

void expectTrue(bool cond, const std::string& msg) {
    std::cout << (cond ? "[PASS] " : "[FAIL] ") << msg << std::endl;
    if (!cond) ++g_failures;
}

std::vector<Eigen::VectorXd> loadCsv(const std::string& path) {
    std::vector<Eigen::VectorXd> rows;
    std::ifstream f(path);
    std::string line;
    while (std::getline(f, line)) {
        std::vector<double> v;
        std::stringstream ss(line);
        std::string cell;
        while (std::getline(ss, cell, ',')) v.push_back(std::stod(cell));
        rows.push_back(Eigen::Map<Eigen::VectorXd>(v.data(), v.size()));
    }
    return rows;
}

bool same(const Eigen::MatrixXd& a, const Eigen::MatrixXd& b) {
    return a.rows() == b.rows() && a.cols() == b.cols() && (a.array() == b.array()).all();
}

void testThreadPool() {
    std::cout << "--- ThreadPool ---" << std::endl;
    expectTrue(ilqr::ThreadPool::currentWorker() == -1, "currentWorker() is -1 outside a pool");

    ilqr::ThreadPool pool(4);
    expectTrue(pool.size() == 4, "pool.size() == 4");
    for (int rep = 0; rep < 3; ++rep) {  // reusable across calls
        const int n = 1000;
        std::vector<std::atomic<int>> hits(n);
        for (auto& h : hits) h = 0;
        std::atomic<bool> ids_ok{true};
        pool.parallelFor(0, n, [&](int i, int w) {
            hits[i]++;
            if (w < 0 || w >= 4 || ilqr::ThreadPool::currentWorker() != w) ids_ok = false;
        });
        bool once = true;
        for (auto& h : hits) once = once && h == 1;
        expectTrue(once, "call " + std::to_string(rep) + ": every index runs exactly once");
        expectTrue(ids_ok, "call " + std::to_string(rep) + ": worker ids in [0, 4) and match currentWorker()");
    }
    expectTrue(ilqr::ThreadPool::currentWorker() == -1, "caller's currentWorker() restored to -1");

    bool threw = false;
    try {
        pool.parallelFor(0, 100, [&](int i, int) {
            if (i == 37) throw std::runtime_error("boom");
        });
    } catch (const std::runtime_error& e) {
        threw = std::string(e.what()) == "boom";
    }
    expectTrue(threw, "an exception in a body reaches the caller");
    int after = 0;
    pool.parallelFor(0, 10, [&](int, int) { /* still works after an exception */ });
    pool.parallelFor(0, 1, [&](int, int) { ++after; });
    expectTrue(after == 1, "pool still usable after an exception");

    ilqr::ThreadPool single(1);
    bool inline_ok = true;
    single.parallelFor(0, 5, [&](int, int) { inline_ok = inline_ok && ilqr::ThreadPool::currentWorker() == -1; });
    expectTrue(inline_ok, "1-thread pool runs inline with currentWorker() == -1 (original code path)");
}

void testRobotUtilsParallel() {
    std::cout << "--- RobotUtils: workers vs single-threaded ---" << std::endl;
    RobotUtils robot;
    if (!robot.loadModel("robots/h1_description/mjcf/scene_linefeet.xml", "left_ankle_link",
                         "right_ankle_link")) {
        expectTrue(false, "load line-foot model (run from the repo root)");
        return;
    }
    robot.setFiniteDiffParams(1e-6, 0);
    robot.setGravity(0.0, 0.0, -9.81);
    robot.setTimeStep(0.01);
    const auto q = loadCsv("data/h1/stepping/q_walk_v010.csv");
    const auto v = loadCsv("data/h1/stepping/v_walk_v010.csv");
    const int nq = robot.nq(), nv = robot.nv(), nx = robot.nx(), nu = robot.nu();
    if ((int)q.size() < 400 || q[0].size() != nq || v[0].size() != nv) {
        expectTrue(false, "load data/h1/stepping/*_walk_v010.csv");
        return;
    }

    // States along the walk (settle, double and single support), slightly different controls.
    const int K = 24;
    std::vector<Eigen::VectorXd> xs(K), us(K);
    Eigen::VectorXd ug;
    for (int k = 0; k < K; ++k) {
        const int row = 10 + 15 * k;
        xs[k].resize(nx);
        xs[k] << q[row], v[row];
        robot.setState(xs[k]);
        robot.computeGravComp(ug);
        us[k] = ug + Eigen::VectorXd::Constant(nu, 0.5 * std::sin(0.3 * k));
    }
    // Live state the workers read from (as during a solve: the measured state).
    robot.setState(xs[0]);

    auto compute = [&](std::vector<Eigen::MatrixXd>& A, std::vector<Eigen::MatrixXd>& B,
                       std::vector<Eigen::Vector3d>& ee, std::vector<Eigen::Vector3d>& com,
                       std::vector<Eigen::VectorXd>& roll, ilqr::ThreadPool* pool) {
        A.assign(K, {}); B.assign(K, {}); ee.assign(K, {}); com.assign(K, {}); roll.assign(K, {});
        auto body = [&](int k, int) {
            robot.linearizeDynamicsFD(xs[k], us[k], A[k], B[k]);
            ee[k] = robot.computeEEPos(xs[k], k % 2);
            com[k] = robot.computeCoM(xs[k]);
            // 10-step rollout from xs[k] (seeded from the live state, as a line-search candidate)
            robot.beginRollout();
            Eigen::VectorXd x = xs[k], xn;
            for (int t = 0; t < 10; ++t) {
                robot.rolloutOneStep(x, us[k], xn);
                x = xn;
            }
            roll[k] = x;
        };
        if (pool) pool->parallelFor(0, K, body);
        else for (int k = 0; k < K; ++k) body(k, 0);
    };

    std::vector<Eigen::MatrixXd> A1, B1, A4, B4;
    std::vector<Eigen::Vector3d> ee1, com1, ee4, com4;
    std::vector<Eigen::VectorXd> r1, r4;
    const Eigen::VectorXd live_before = [&] { Eigen::VectorXd x; robot.getState(x); return x; }();
    compute(A1, B1, ee1, com1, r1, nullptr);

    robot.setNumWorkers(4);
    expectTrue(robot.numWorkers() == 4, "setNumWorkers(4) allocates 4 worker buffer sets");
    ilqr::ThreadPool pool(4);
    compute(A4, B4, ee4, com4, r4, &pool);

    bool ab = true, kin = true, ro = true;
    for (int k = 0; k < K; ++k) {
        ab = ab && same(A1[k], A4[k]) && same(B1[k], B4[k]);
        kin = kin && same(ee1[k], ee4[k]) && same(com1[k], com4[k]);
        ro = ro && same(r1[k], r4[k]);
    }
    expectTrue(A1[0].rows() == nx && A1[0].cols() == nx && B1[0].cols() == nu, "A/B dimensions");
    expectTrue(ab, "FD linearization on 4 workers bit-identical to single-threaded (24 walking states)");
    expectTrue(kin, "computeEEPos / computeCoM on workers bit-identical");
    expectTrue(ro, "10-step rollouts on workers bit-identical");
    Eigen::VectorXd live_after;
    robot.getState(live_after);
    expectTrue(same(live_before, live_after), "live simulation state untouched by worker computations");

    // Single-threaded path after workers are freed still gives the same answer.
    robot.setNumWorkers(0);
    std::vector<Eigen::MatrixXd> A0, B0;
    std::vector<Eigen::Vector3d> ee0, com0;
    std::vector<Eigen::VectorXd> r0;
    compute(A0, B0, ee0, com0, r0, nullptr);
    bool again = true;
    for (int k = 0; k < K; ++k) again = again && same(A0[k], A1[k]) && same(r0[k], r1[k]);
    expectTrue(robot.numWorkers() == 0 && again, "setNumWorkers(0) returns to the shared buffers, same results");
}

}  // namespace

int main() {
    testThreadPool();
    testRobotUtilsParallel();
    if (g_failures > 0) {
        std::cerr << g_failures << " check(s) failed." << std::endl;
        return 1;
    }
    std::cout << "All checks passed." << std::endl;
    return 0;
}
