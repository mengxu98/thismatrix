#ifndef THISMATRIX_BLAS_INTERNAL_H
#define THISMATRIX_BLAS_INTERNAL_H

#include <RcppArmadillo.h>
#include "dynload.h"
#include "thread_utils.h"

namespace thismatrix_blas {

enum { cblas_col_major = 102, cblas_no_trans = 111, cblas_lower = 122 };

using dsyrk_ptr = void (*)(int, int, int, int, int, double, const double*, int,
                           double, double*, int);

inline dsyrk_ptr resolve_cblas_dsyrk() {
  static dsyrk_ptr fn = nullptr;
  static bool checked = false;
  if (checked) {
    return fn;
  }
  checked = true;
  const char* candidates[] = {
      nullptr,
      "/System/Library/Frameworks/Accelerate.framework/Accelerate",
      "libopenblas.so.0",
      "libopenblas.so",
      "libmkl_rt.so",
      "libblis.so.4",
      "libblis.so.3",
      "libblis.so",
      "libblas.so.3",
      "libblas.so",
      "Rblas.dll",
      "libopenblas.dll",
      "openblas.dll",
      "mkl_rt.dll",
      nullptr};
  for (int i = 0; candidates[i] != nullptr || i == 0; ++i) {
    void* handle = open_dynamic_library(candidates[i]);
    if (handle == nullptr) {
      continue;
    }
    auto sym =
        reinterpret_cast<dsyrk_ptr>(find_dynamic_symbol(handle, "cblas_dsyrk"));
    if (sym != nullptr) {
      fn = sym;
      return fn;
    }
  }
  return nullptr;
}

inline bool cblas_dsyrk_accumulate(const arma::mat& X, arma::mat& gram,
                                   bool accumulate, bool mirror_upper = true) {
  dsyrk_ptr dsyrk = resolve_cblas_dsyrk();
  if (dsyrk == nullptr) {
    return false;
  }
  const int features = static_cast<int>(X.n_rows);
  const int cells = static_cast<int>(X.n_cols);
  if (!accumulate || static_cast<int>(gram.n_rows) != features ||
      static_cast<int>(gram.n_cols) != features) {
    gram.set_size(features, features);
    accumulate = false;
  }
  dsyrk(cblas_col_major, cblas_lower, cblas_no_trans, features, cells, 1.0,
        X.memptr(), features, accumulate ? 1.0 : 0.0, gram.memptr(), features);
  if (mirror_upper) {
    for (int col = 0; col < features; ++col) {
      for (int row = col + 1; row < features; ++row) {
        gram(col, row) = gram(row, col);
      }
    }
  }
  return true;
}

class BlasThreadGuard {
 public:
  explicit BlasThreadGuard(int requested) {
    previous_blas_ = blas_get_num_threads();
    if (requested > 0) {
      void* handle = open_dynamic_library(nullptr);
      if (handle != nullptr) {
        auto parallel = reinterpret_cast<int (*)()>(
            find_dynamic_symbol(handle, "openblas_get_parallel"));
        if (parallel != nullptr && parallel() == 2) {
          void* omp_provider = handle;
#ifndef _WIN32
          Dl_info provider;
          if (dladdr(reinterpret_cast<void*>(parallel), &provider) != 0 &&
              provider.dli_fname != nullptr) {
            void* reopened = open_dynamic_library(provider.dli_fname);
            if (reopened != nullptr) {
              dlclose(handle);
              omp_provider = reopened;
            }
          }
#endif
          auto get_omp = reinterpret_cast<int (*)()>(
              find_dynamic_symbol(omp_provider, "omp_get_max_threads"));
          auto set_omp = reinterpret_cast<void (*)(int)>(
              find_dynamic_symbol(omp_provider, "omp_set_num_threads"));
          if (get_omp != nullptr && set_omp != nullptr) {
            previous_omp_ = get_omp();
            set_omp_ = set_omp;
            omp_handle_ = omp_provider;
            set_omp_(requested);
            omp_provider = nullptr;
          }
#ifndef _WIN32
          if (omp_provider != nullptr) {
            dlclose(omp_provider);
          }
#endif
        } else {
#ifndef _WIN32
          dlclose(handle);
#endif
        }
      }
      blas_set_num_threads(requested);
    }
  }

  ~BlasThreadGuard() noexcept {
    if (previous_blas_ > 0) {
      blas_set_num_threads(previous_blas_);
    }
    if (previous_omp_ > 0 && set_omp_ != nullptr) {
      set_omp_(previous_omp_);
    }
#ifndef _WIN32
    if (omp_handle_ != nullptr) {
      dlclose(omp_handle_);
    }
#endif
  }

  BlasThreadGuard(const BlasThreadGuard&) = delete;
  BlasThreadGuard& operator=(const BlasThreadGuard&) = delete;

 private:
  int previous_blas_ = 0;
  int previous_omp_ = 0;
  void* omp_handle_ = nullptr;
  void (*set_omp_)(int) = nullptr;
};

}

#endif
