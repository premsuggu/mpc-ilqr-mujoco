#pragma once
// Minimal fixed-size thread pool for the iLQR solver's per-node / per-candidate work
// (docs/work-log.md Phase 35, Phase B). Header-only, standard library only.
//
// Usage:
//     ThreadPool pool(4);                           // caller + 3 helper threads
//     pool.parallelFor(0, N, [&](int i, int worker) {
//         // worker in [0, pool.size()): index of a per-worker scratch buffer to use
//     });
//
// - parallelFor blocks until every index ran once; the calling thread works too (worker 0).
// - Indices are handed out dynamically, so which worker runs which index is NOT fixed: work that
//   must be reproducible may use a worker's scratch buffer only for state it fully resets per
//   index (as RobotUtils does), never carry results between indices through it.
// - ThreadPool::currentWorker() is the worker index of the calling thread inside a parallelFor
//   body and -1 everywhere else, so code deep in a call chain (RobotUtils kinematics helpers) can
//   pick its per-worker buffer without threading a parameter through every signature.
// - The first exception thrown by a body is rethrown on the calling thread after all workers stop.
// - size() == 1 runs the body inline on the caller with currentWorker() == -1, i.e. exactly the
//   pre-threading code path (shared buffers).
// - Not reentrant: a body must not call parallelFor on the same pool.

#include <algorithm>
#include <atomic>
#include <condition_variable>
#include <exception>
#include <functional>
#include <mutex>
#include <thread>
#include <vector>

namespace ilqr {

class ThreadPool {
public:
    explicit ThreadPool(int num_threads) : size_(std::max(1, num_threads)) {
        for (int w = 1; w < size_; ++w) {
            helpers_.emplace_back([this, w] { helperLoop(w); });
        }
    }

    ~ThreadPool() {
        {
            std::lock_guard<std::mutex> lock(mutex_);
            stop_ = true;
        }
        wake_.notify_all();
        for (auto& t : helpers_) t.join();
    }

    ThreadPool(const ThreadPool&) = delete;
    ThreadPool& operator=(const ThreadPool&) = delete;

    int size() const { return size_; }

    static int currentWorker() { return tls_worker_; }

    // Number of hardware threads (>= 1), for a "use all cores" default.
    static int hardwareThreads() {
        const unsigned n = std::thread::hardware_concurrency();
        return n == 0 ? 1 : static_cast<int>(n);
    }

    void parallelFor(int begin, int end, const std::function<void(int, int)>& body) {
        if (end <= begin) return;
        if (size_ == 1) {
            for (int i = begin; i < end; ++i) body(i, 0);
            return;
        }
        {
            std::lock_guard<std::mutex> lock(mutex_);
            body_ = &body;
            next_.store(begin);
            end_ = end;
            error_ = nullptr;
            active_helpers_ = size_ - 1;
            ++generation_;
        }
        wake_.notify_all();

        const int saved = tls_worker_;
        tls_worker_ = 0;
        runIndices(0);
        tls_worker_ = saved;

        std::unique_lock<std::mutex> lock(mutex_);
        done_.wait(lock, [this] { return active_helpers_ == 0; });
        body_ = nullptr;
        if (error_) std::rethrow_exception(error_);
    }

private:
    void runIndices(int worker) {
        for (;;) {
            const int i = next_.fetch_add(1);
            if (i >= end_) return;
            try {
                (*body_)(i, worker);
            } catch (...) {
                std::lock_guard<std::mutex> lock(mutex_);
                if (!error_) error_ = std::current_exception();
                next_.store(end_);  // stop handing out further indices
            }
        }
    }

    void helperLoop(int worker) {
        tls_worker_ = worker;
        long seen = 0;
        for (;;) {
            {
                std::unique_lock<std::mutex> lock(mutex_);
                wake_.wait(lock, [&] { return stop_ || generation_ != seen; });
                if (stop_) return;
                seen = generation_;
            }
            runIndices(worker);
            {
                std::lock_guard<std::mutex> lock(mutex_);
                if (--active_helpers_ == 0) done_.notify_one();
            }
        }
    }

    const int size_;
    std::vector<std::thread> helpers_;
    std::mutex mutex_;
    std::condition_variable wake_, done_;
    bool stop_ = false;
    long generation_ = 0;
    int active_helpers_ = 0;
    const std::function<void(int, int)>* body_ = nullptr;
    std::atomic<int> next_{0};
    int end_ = 0;
    std::exception_ptr error_;

    static inline thread_local int tls_worker_ = -1;
};

}  // namespace ilqr
