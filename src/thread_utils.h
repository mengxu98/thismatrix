#ifndef THISMATRIX_THREAD_UTILS_H
#define THISMATRIX_THREAD_UTILS_H

#include <algorithm>
#include <atomic>
#include <condition_variable>
#include <cstdlib>
#include <exception>
#include <mutex>
#include <thread>
#include <type_traits>
#include <vector>
#include "dynload.h"
#ifdef _OPENMP
#include <omp.h>
#elif !defined(_WIN32)
#include <pthread.h>
#endif

namespace thismatrix_parallel {

inline int max_available_threads() {
#ifdef _OPENMP
  int available = omp_get_max_threads();
  const int tlim = omp_get_thread_limit();
  if (tlim > 0 && tlim < available) {
    available = tlim;
  }
  return available < 1 ? 1 : available;
#else
  unsigned int hw = std::thread::hardware_concurrency();
  int available = hw > 0 ? static_cast<int>(hw) : 1;
  if (const char* env = std::getenv("OMP_NUM_THREADS")) {
    char* endp = nullptr;
    long parsed = std::strtol(env, &endp, 10);
    if (endp != env && parsed > 0 && parsed < 4096) {
      available = static_cast<int>(parsed);
    }
  }
  if (const char* lim = std::getenv("OMP_THREAD_LIMIT")) {
    char* endp = nullptr;
    long parsed = std::strtol(lim, &endp, 10);
    if (endp != lim && parsed > 0 && parsed < available) {
      available = static_cast<int>(parsed);
    }
  }
  return available < 1 ? 1 : available;
#endif
}

#ifndef _OPENMP
class StaticThreadPool {
 public:
  using TaskFn = void (*)(void*, int);

  static StaticThreadPool& instance() {
    auto*& p = raw_ptr();
    if (!p) {
      p = new StaticThreadPool();
#ifndef _WIN32
      static std::once_flag fork_once;
      std::call_once(fork_once, []() {
        pthread_atfork(nullptr, nullptr, &StaticThreadPool::after_fork_child);
      });
#endif
      static PoolDestroyer destroyer;
      (void)destroyer;
    }
    return *p;
  }

  void run(int threads, TaskFn fn, void* ctx) {
    if (threads <= 1 || in_worker_flag()) {
      for (int t = 0; t < threads; ++t) {
        fn(ctx, t);
      }
      return;
    }

    std::unique_lock<std::mutex> run_lock(run_mu_);
    ensure_workers(threads - 1);

    {
      std::lock_guard<std::mutex> lk(mu_);
      task_fn_ = fn;
      task_ctx_ = ctx;
      active_workers_ = threads - 1;
      remaining_.store(threads - 1, std::memory_order_release);
      ++gen_;
    }
    cv_work_.notify_all();

    fn(ctx, 0);

    if (remaining_.load(std::memory_order_acquire) > 0) {
      std::unique_lock<std::mutex> lk(mu_);
      cv_done_.wait(lk, [&]() {
        return remaining_.load(std::memory_order_acquire) == 0;
      });
    }
  }

  void shutdown() {
    std::unique_lock<std::mutex> run_lock(run_mu_);
    {
      std::lock_guard<std::mutex> lk(mu_);
      stop_ = true;
      ++gen_;
    }
    cv_work_.notify_all();
    for (auto& th : workers_) {
      if (th.joinable()) th.join();
    }
    workers_.clear();
  }

 private:
  struct PoolDestroyer {
    ~PoolDestroyer() {
      auto*& p = raw_ptr();
      if (p != nullptr) {
        p->shutdown();
        delete p;
        p = nullptr;
      }
    }
  };

  StaticThreadPool() = default;

  static bool& in_worker_flag() {
    thread_local bool flag = false;
    return flag;
  }

  static StaticThreadPool*& raw_ptr() {
    static StaticThreadPool* p = nullptr;
    return p;
  }

#ifndef _WIN32
  static void after_fork_child() { raw_ptr() = nullptr; }
#endif

  void ensure_workers(int needed) {
    if (static_cast<int>(workers_.size()) >= needed) return;
    const int cur = static_cast<int>(workers_.size());
    workers_.reserve(static_cast<std::size_t>(needed));
    for (int id = cur + 1; id <= needed; ++id) {
      workers_.emplace_back([this, id]() { worker_loop(id); });
    }
  }

  void worker_loop(int tid) {
    in_worker_flag() = true;
    uint64_t seen_gen = 0;
    while (true) {
      TaskFn fn = nullptr;
      void* ctx = nullptr;
      {
        std::unique_lock<std::mutex> lk(mu_);
        cv_work_.wait(lk, [&]() { return stop_ || gen_ != seen_gen; });
        if (stop_) return;
        seen_gen = gen_;
        if (tid <= active_workers_) {
          fn = task_fn_;
          ctx = task_ctx_;
        }
      }
      if (fn != nullptr) {
        fn(ctx, tid);
        if (remaining_.fetch_sub(1, std::memory_order_acq_rel) == 1) {
          std::lock_guard<std::mutex> lk(mu_);
          cv_done_.notify_one();
        }
      }
    }
  }

  std::mutex run_mu_;
  std::mutex mu_;
  std::condition_variable cv_work_;
  std::condition_variable cv_done_;
  std::vector<std::thread> workers_;
  TaskFn task_fn_ = nullptr;
  void* task_ctx_ = nullptr;
  int active_workers_ = 0;
  uint64_t gen_ = 0;
  bool stop_ = false;
  std::atomic<int> remaining_{0};
};

template <class F>
inline void pool_dispatch(int threads, F&& fn) {
  using Fn = typename std::remove_reference<F>::type;
  struct Ctx {
    Fn* f;
  };
  Ctx ctx{&fn};
  auto thunk = [](void* p, int tid) { (*static_cast<Ctx*>(p)->f)(tid); };
  StaticThreadPool::instance().run(threads, thunk, &ctx);
}
#endif

template <class F>
inline void parallel_for_dynamic(std::size_t n_items, int n_threads, F&& fn) {
  if (n_items == 0) return;
  const int threads = std::max(
      1, std::min<int>(n_threads,
                       static_cast<int>(std::min<std::size_t>(n_items, 1024))));
  if (threads <= 1 || n_items <= 1) {
    for (std::size_t i = 0; i < n_items; ++i) {
      fn(0, i);
    }
    return;
  }

  std::vector<std::exception_ptr> errors(static_cast<std::size_t>(threads));
#ifdef _OPENMP
#pragma omp parallel num_threads(threads)
  {
    const int tid = omp_get_thread_num();
#pragma omp for schedule(dynamic, 1)
    for (std::size_t i = 0; i < n_items; ++i) {
      if (errors[static_cast<std::size_t>(tid)]) continue;
      try {
        fn(tid, i);
      } catch (...) {
        errors[static_cast<std::size_t>(tid)] = std::current_exception();
      }
    }
  }
#else
  std::atomic<std::size_t> next_idx{0};
  pool_dispatch(threads, [&](int tid) {
    try {
      while (true) {
        const std::size_t i = next_idx.fetch_add(1, std::memory_order_relaxed);
        if (i >= n_items) break;
        fn(tid, i);
      }
    } catch (...) {
      errors[static_cast<std::size_t>(tid)] = std::current_exception();
    }
  });
#endif
  for (const auto& e : errors) {
    if (e) std::rethrow_exception(e);
  }
}

template <class F>
inline void parallel_for_static(std::size_t n_items, int n_threads, F&& fn) {
  if (n_items == 0) return;
  const int threads = std::max(
      1, std::min<int>(n_threads,
                       static_cast<int>(std::min<std::size_t>(n_items, 1024))));
  if (threads <= 1) {
    fn(0, 0, n_items);
    return;
  }

  std::vector<std::exception_ptr> errors(static_cast<std::size_t>(threads));
  auto run_slice = [&](int tid, int actual) {
    const std::size_t beg = (static_cast<std::size_t>(tid) * n_items) /
                            static_cast<std::size_t>(actual);
    const std::size_t end = (static_cast<std::size_t>(tid + 1) * n_items) /
                            static_cast<std::size_t>(actual);
    if (beg >= end) return;
    try {
      fn(tid, beg, end);
    } catch (...) {
      errors[static_cast<std::size_t>(tid)] = std::current_exception();
    }
  };

#ifdef _OPENMP
#pragma omp parallel num_threads(threads)
  {
    const int tid = omp_get_thread_num();
    const int actual = omp_get_num_threads();
    run_slice(tid, actual);
  }
#else
  pool_dispatch(threads, [&](int tid) { run_slice(tid, threads); });
#endif
  for (const auto& e : errors) {
    if (e) std::rethrow_exception(e);
  }
}

template <class F>
inline void parallel_regions(int n_threads, F&& fn) {
  const int threads = std::max(1, n_threads);
  if (threads <= 1) {
    fn(0, 1);
    return;
  }
  std::vector<std::exception_ptr> errors(static_cast<std::size_t>(threads));
  auto run_region = [&](int tid, int actual) {
    try {
      fn(tid, actual);
    } catch (...) {
      errors[static_cast<std::size_t>(tid)] = std::current_exception();
    }
  };
#ifdef _OPENMP
#pragma omp parallel num_threads(threads)
  {
    const int tid = omp_get_thread_num();
    const int actual = omp_get_num_threads();
    run_region(tid, actual);
  }
#else
  pool_dispatch(threads, [&](int tid) { run_region(tid, threads); });
#endif
  for (const auto& e : errors) {
    if (e) std::rethrow_exception(e);
  }
}

}

inline int omp_thread_count(int requested, int n_tasks = -1) {
  int available = thismatrix_parallel::max_available_threads();
  int n = requested > 0 ? std::min(requested, available) : available;
  if (n_tasks >= 0 && n > n_tasks) {
    n = n_tasks;
  }
  if (n < 1) {
    n = 1;
  }
  return n;
}

inline void blas_set_num_threads(int n) {
  typedef void (*set_fn)(int);
  static set_fn fn = nullptr;
  static bool loaded = false;
  if (!loaded) {
    loaded = true;
    void* self = open_dynamic_library(nullptr);
    if (self != nullptr) {
      fn = reinterpret_cast<set_fn>(
          find_dynamic_symbol(self, "openblas_set_num_threads"));
      if (fn == nullptr) {
        fn = reinterpret_cast<set_fn>(
            find_dynamic_symbol(self, "MKL_Set_Num_Threads"));
      }
    }
  }
  if (fn != nullptr && n > 0) {
    fn(n);
  }
}

inline int blas_get_num_threads() {
  typedef int (*get_fn)();
  static get_fn fn = nullptr;
  static bool loaded = false;
  if (!loaded) {
    loaded = true;
    void* self = open_dynamic_library(nullptr);
    if (self != nullptr) {
      fn = reinterpret_cast<get_fn>(
          find_dynamic_symbol(self, "openblas_get_num_threads"));
      if (fn == nullptr) {
        fn = reinterpret_cast<get_fn>(
            find_dynamic_symbol(self, "MKL_Get_Max_Threads"));
      }
    }
  }
  return fn == nullptr ? 0 : fn();
}

#endif
