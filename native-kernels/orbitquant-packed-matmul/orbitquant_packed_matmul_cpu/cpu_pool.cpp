#include "cpu_pool.h"
#include "cpu_threads.h"

#include <atomic>
#include <condition_variable>
#include <cstddef>
#include <exception>
#include <mutex>
#include <thread>

#if !defined(_WIN32)
#include <pthread.h>
#endif

namespace orbitquant::cpu {
namespace {

struct Job {
  std::vector<std::pair<std::int64_t, std::int64_t>> const *ranges;
  std::function<void(std::int64_t, std::int64_t)> const *fn;
  std::atomic<std::size_t> next_range{0};
  std::atomic<int> pending_workers{0};
  std::mutex error_mutex;
  std::exception_ptr error;
};

class WorkerPool {
 public:
  static WorkerPool &instance() {
    std::lock_guard<std::mutex> lock(mutex);
    if (pool == nullptr) {
      pool = new WorkerPool(requested_threads() - 1);
    }
    return *pool;
  }

  // The pool is never deleted: joining workers during static destruction can
  // deadlock interpreter teardown.
  static inline std::mutex mutex;
  static inline WorkerPool *pool = nullptr;

  int worker_count() const {
    return worker_count_;
  }

  void run(Job &job) {
    // The workers serve one job at a time; threads that come together take turns.
    std::lock_guard<std::mutex> turn(turn_);
    {
      std::lock_guard<std::mutex> lock(mutex_);
      job.pending_workers.store(worker_count_, std::memory_order_relaxed);
      job_ = &job;
      ++generation_;
    }
    wake_cv_.notify_all();
    drain(job);
    std::unique_lock<std::mutex> lock(mutex_);
    done_cv_.wait(lock, [&job] {
      return job.pending_workers.load(std::memory_order_acquire) == 0;
    });
    job_ = nullptr;
    lock.unlock();
    if (job.error) {
      std::rethrow_exception(job.error);
    }
  }

 private:
  explicit WorkerPool(int requested_workers) {
    try {
      while (worker_count_ < requested_workers) {
        std::thread([this] { worker_loop(); }).detach();
        ++worker_count_;
      }
    } catch (std::exception const &) {
      // The system refuses more threads: the pool works with those it has.
    }
  }

  static void drain(Job &job) {
    const std::size_t range_count = job.ranges->size();
    for (;;) {
      const std::size_t index =
          job.next_range.fetch_add(1, std::memory_order_relaxed);
      if (index >= range_count) {
        return;
      }
      auto const &range = (*job.ranges)[index];
      try {
        (*job.fn)(range.first, range.second);
      } catch (...) {
        // The caller rethrows it when no thread uses the job any more.
        std::lock_guard<std::mutex> lock(job.error_mutex);
        job.error = std::current_exception();
        job.next_range.store(range_count, std::memory_order_relaxed);
      }
    }
  }

  void worker_loop() {
    std::uint64_t seen_generation = 0;
    for (;;) {
      Job *job = nullptr;
      {
        std::unique_lock<std::mutex> lock(mutex_);
        wake_cv_.wait(lock, [this, seen_generation] {
          return generation_ != seen_generation;
        });
        seen_generation = generation_;
        job = job_;
      }
      if (job == nullptr) {
        continue;
      }
      drain(*job);
      if (job->pending_workers.fetch_sub(1, std::memory_order_acq_rel) == 1) {
        std::lock_guard<std::mutex> lock(mutex_);
        done_cv_.notify_all();
      }
    }
  }

  int worker_count_ = 0;
  std::mutex turn_;
  std::mutex mutex_;
  std::condition_variable wake_cv_;
  std::condition_variable done_cv_;
  Job *job_ = nullptr;
  std::uint64_t generation_ = 0;
};

#if !defined(_WIN32)
// A forked process has none of the workers and starts its own pool. fork()
// waits for the mutex, so the child never inherits it locked. This runs when
// the library loads: a fork() during the first use of a function-local static
// would leave the child with a static that never gets ready.
[[maybe_unused]] const int registered = [] {
  requested_threads();
  return pthread_atfork(
      [] { WorkerPool::mutex.lock(); }, [] { WorkerPool::mutex.unlock(); }, [] {
        WorkerPool::mutex.unlock();
        WorkerPool::pool = nullptr;
      });
}();
#endif

}  // namespace

void run_ranges(
    std::vector<std::pair<std::int64_t, std::int64_t>> const &ranges,
    std::function<void(std::int64_t, std::int64_t)> const &fn) {
  if (ranges.empty()) {
    return;
  }
  if (ranges.size() == 1) {
    fn(ranges.front().first, ranges.front().second);
    return;
  }
  WorkerPool &pool = WorkerPool::instance();
  if (pool.worker_count() == 0) {
    for (auto const &range : ranges) {
      fn(range.first, range.second);
    }
    return;
  }
  Job job;
  job.ranges = &ranges;
  job.fn = &fn;
  pool.run(job);
}

}  // namespace orbitquant::cpu
