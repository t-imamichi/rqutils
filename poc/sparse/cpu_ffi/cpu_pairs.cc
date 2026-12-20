// XLA FFI handlers applying the "pairs" operator row by row on the CPU, for poc/sparse/cpu_pairs.py: native
// float64, one pass over each row's entries for up to two columns, rows in blocks pulled by a persistent thread
// pool. No scatter, so no write conflicts. CpuPairs stores mlx_fixed.py's row layout, a factor per entry;
// CpuPairsLean stores a source and an X group per entry and recomputes the factor from the row's state bits,
// reading the diagonal and the states from the solve's own arrays. poc/sparse/mlx-pairs.md, sections 20-21.

#include <algorithm>
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstdint>
#include <cstring>
#include <functional>
#include <mutex>
#include <thread>
#include <vector>

#include "xla/ffi/api/ffi.h"

namespace ffi = xla::ffi;

// Runs one task on every thread, the caller's included, and waits for all of them.
class Pool {
 public:
  explicit Pool(int threads) {
    for (int k = 1; k < threads; ++k) workers_.emplace_back([this] { loop(); });
  }
  int size() const { return static_cast<int>(workers_.size()) + 1; }
  void run(const std::function<void()>& task) {
    {
      std::lock_guard<std::mutex> lock(mutex_);
      task_ = &task;
      pending_ = static_cast<int>(workers_.size());
      ++generation_;
    }
    wake_.notify_all();
    task();
    std::unique_lock<std::mutex> lock(mutex_);
    done_.wait(lock, [this] { return pending_ == 0; });
  }

 private:
  void loop() {
    uint64_t seen = 0;
    for (;;) {
      const std::function<void()>* task;
      {
        std::unique_lock<std::mutex> lock(mutex_);
        wake_.wait(lock, [&] { return generation_ != seen; });
        seen = generation_;
        task = task_;
      }
      (*task)();
      std::lock_guard<std::mutex> lock(mutex_);
      if (--pending_ == 0) done_.notify_one();
    }
  }
  std::vector<std::thread> workers_;
  std::mutex mutex_;
  std::condition_variable wake_, done_;
  const std::function<void()>* task_ = nullptr;
  int pending_ = 0;
  uint64_t generation_ = 0;
};

enum { kCalls, kColumns, kHandler, kCalls1, kSeconds1, kCalls2, kSeconds2, kThreads, kStats };
struct Operator {
  int32_t n = 0;
  std::vector<int32_t> start, degree, src;
  std::vector<double> fr, fi;  // each entry's factor, real and imaginary parts
  Pool* pool = nullptr;        // leaked on purpose: joining at exit would wait on idle workers
  double stats[kStats] = {};
};
static std::mutex op_mutex;
static Operator op;
constexpr int64_t kBlock = 4096;  // rows per block pulled from the shared counter

// Copies the operator: start, degree (n each), src, fr, fi (entries each). threads <= 0: every hardware thread.
// The pool is made on the first load and kept. Clears the stats.
extern "C" int64_t CpuPairsLoad(int64_t n, int64_t entries, const int32_t* start, const int32_t* degree,
                                const int32_t* src, const double* fr, const double* fi, int64_t threads) {
  std::lock_guard<std::mutex> lock(op_mutex);
  if (n <= 0 || n > INT32_MAX || entries <= 0) return -1;
  op.n = static_cast<int32_t>(n);
  op.start.assign(start, start + n);
  op.degree.assign(degree, degree + n);
  op.src.assign(src, src + entries);
  op.fr.assign(fr, fr + entries);
  op.fi.assign(fi, fi + entries);
  int want = threads > 0 ? static_cast<int>(threads) : static_cast<int>(std::thread::hardware_concurrency());
  if (op.pool == nullptr || op.pool->size() != want) op.pool = new Pool(std::max(want, 1));
  std::fill(op.stats, op.stats + kStats, 0.0);
  op.stats[kThreads] = op.pool->size();
  return 0;
}

extern "C" void CpuPairsStats(double* out) {
  std::lock_guard<std::mutex> lock(op_mutex);
  std::copy(op.stats, op.stats + kStats, out);
}

// Rows [begin, end) of columns k and k + 1 (B = 2) or k alone; x and y hold re, im pairs when Complex.
template <bool Complex, int B>
static void rows(const double* x, double* y, size_t k, int64_t begin, int64_t end) {
  const size_t n = static_cast<size_t>(op.n);
  const int32_t* start = op.start.data();
  const int32_t* degree = op.degree.data();
  const int32_t* src = op.src.data();
  const double* fr = op.fr.data();
  const double* fi = op.fi.data();
  for (int64_t t = begin; t < end; ++t) {
    double re[B] = {}, im[B] = {};
    for (int64_t e = start[t], stop = start[t] + degree[t]; e < stop; ++e) {
      const size_t s = static_cast<size_t>(src[e]);
      for (int b = 0; b < B; ++b) {
        if constexpr (Complex) {
          const double* v = x + 2 * ((k + b) * n + s);
          re[b] += fr[e] * v[0] - fi[e] * v[1];
          im[b] += fr[e] * v[1] + fi[e] * v[0];
        } else {
          re[b] += fr[e] * x[(k + b) * n + s];
        }
      }
    }
    for (int b = 0; b < B; ++b) {
      if constexpr (Complex) {
        y[2 * ((k + b) * n + t)] = re[b];
        y[2 * ((k + b) * n + t) + 1] = im[b];
      } else {
        y[(k + b) * n + t] = re[b];
      }
    }
  }
}

template <bool Complex>
static void apply(const double* x, double* y, size_t columns) {
  const int64_t n = op.n;
  const int64_t blocks = (n + kBlock - 1) / kBlock;
  std::atomic<int64_t> next{0};
  op.pool->run([&] {
    for (int64_t b; (b = next.fetch_add(1, std::memory_order_relaxed)) < blocks;) {
      int64_t begin = b * kBlock, end = std::min(n, begin + kBlock);
      for (size_t k = 0; k < columns; k += 2) {
        if (columns - k >= 2) {
          rows<Complex, 2>(x, y, k, begin, end);
        } else {
          rows<Complex, 1>(x, y, k, begin, end);
        }
      }
    }
  });
}

// y = H x for x of shape (..., n), float64 or complex128. A float64 x uses only the factors' real parts: the real
// part of the complex product, bit-identical to it whenever the factors are real (no FMA contraction).
static ffi::Error PairsImpl(ffi::AnyBuffer x, ffi::Result<ffi::AnyBuffer> y) {
  auto begin = std::chrono::steady_clock::now();
  std::lock_guard<std::mutex> lock(op_mutex);
  if (op.n == 0) return ffi::Error::Internal("CpuPairs: no operator loaded (CpuPairsLoad)");
  bool complex = x.element_type() == ffi::DataType::C128;
  if (!complex && x.element_type() != ffi::DataType::F64) {
    return ffi::Error::InvalidArgument("CpuPairs: vec must be float64 or complex128");
  }
  if (y->element_type() != x.element_type() || y->size_bytes() != x.size_bytes()) {
    return ffi::Error::InvalidArgument("CpuPairs: the output must match vec");
  }
  size_t n = static_cast<size_t>(op.n);
  if (x.element_count() == 0 || x.element_count() % n != 0) {
    return ffi::Error::InvalidArgument("CpuPairs: vec's last axis must be the operator's " + std::to_string(n));
  }
  size_t columns = x.element_count() / n;
  auto* in = static_cast<const double*>(x.untyped_data());
  auto* out = static_cast<double*>(y->untyped_data());
  if (complex) {
    apply<true>(in, out, columns);
  } else {
    apply<false>(in, out, columns);
  }
  double seconds = std::chrono::duration<double>(std::chrono::steady_clock::now() - begin).count();
  op.stats[kCalls] += 1;
  op.stats[kColumns] += static_cast<double>(columns);
  op.stats[kHandler] += seconds;
  if (columns <= 2) {
    op.stats[columns == 1 ? kCalls1 : kCalls2] += 1;
    op.stats[columns == 1 ? kSeconds1 : kSeconds2] += seconds;
  }
  return ffi::Error::Success();
}

XLA_FFI_DEFINE_HANDLER_SYMBOL(CpuPairs, PairsImpl, ffi::Ffi::Bind().Arg<ffi::AnyBuffer>().Ret<ffi::AnyBuffer>());

// ---- CpuPairsLean ----

struct Lean {
  int32_t n = 0;
  int32_t groups = 0;
  int32_t bytes = 0;            // packed bytes per state
  std::vector<int32_t> start;   // n + 1 row pointers
  std::vector<int32_t> src;     // per entry
  std::vector<uint8_t> group8;  // per entry, when groups <= 256
  std::vector<uint16_t> group16;
  std::vector<int32_t> koff;    // groups + 1: each group's Z terms
  std::vector<uint64_t> z;      // per term, `words` words: the state's packed bytes, zero-padded
  std::vector<double> cr, ci;   // per term
  int words = 0;
  double stats[kStats] = {};
};
static Lean lean;

// Copies the lean operator: start (n + 1), src and group (entries, group as uint16), the groups' term offsets
// koff (groups + 1), Z masks z (terms x bytes, uint8) and coefficients cr, ci (terms).
extern "C" int64_t CpuPairsLeanLoad(int64_t n, int64_t entries, int64_t groups, int64_t bytes,
                                    const int32_t* start, const int32_t* src, const uint16_t* group,
                                    const int32_t* koff, const uint8_t* z, const double* cr, const double* ci,
                                    int64_t threads) {
  std::lock_guard<std::mutex> lock(op_mutex);
  if (n <= 0 || n > INT32_MAX || entries < 0 || groups <= 0 || groups > 65536 || bytes <= 0) return -1;
  lean.n = static_cast<int32_t>(n);
  lean.groups = static_cast<int32_t>(groups);
  lean.bytes = static_cast<int32_t>(bytes);
  lean.words = static_cast<int>((bytes + 7) / 8);
  lean.start.assign(start, start + n + 1);
  lean.src.assign(src, src + entries);
  lean.group8.clear();
  lean.group16.clear();
  if (groups <= 256) {
    lean.group8.resize(entries);
    for (int64_t e = 0; e < entries; ++e) lean.group8[e] = static_cast<uint8_t>(group[e]);
  } else {
    lean.group16.assign(group, group + entries);
  }
  lean.koff.assign(koff, koff + groups + 1);
  int64_t terms = koff[groups];
  lean.z.assign(static_cast<size_t>(terms) * lean.words, 0);
  for (int64_t k = 0; k < terms; ++k) std::memcpy(&lean.z[k * lean.words], z + k * bytes, bytes);
  lean.cr.assign(cr, cr + terms);
  lean.ci.assign(ci, ci + terms);
  int want = threads > 0 ? static_cast<int>(threads) : static_cast<int>(std::thread::hardware_concurrency());
  if (op.pool == nullptr || op.pool->size() != want) op.pool = new Pool(std::max(want, 1));
  std::fill(lean.stats, lean.stats + kStats, 0.0);
  lean.stats[kThreads] = op.pool->size();
  return 0;
}

extern "C" void CpuPairsLeanStats(double* out) {
  std::lock_guard<std::mutex> lock(op_mutex);
  std::copy(lean.stats, lean.stats + kStats, out);
}

// H[t, s] for the entry of group g in row t: sum_k c_k (1 - 2 parity(state_t & z_k)), as _entry_factors.
template <bool Complex>
static inline void lean_factor(const uint64_t* state, int g, double& fr, double& fi) {
  fr = fi = 0.0;
  const int words = lean.words;
  for (int32_t k = lean.koff[g], stop = lean.koff[g + 1]; k < stop; ++k) {
    const uint64_t* zk = &lean.z[static_cast<size_t>(k) * words];
    uint64_t bits = 0;
    for (int w = 0; w < words; ++w) bits ^= state[w] & zk[w];
    double sign = __builtin_popcountll(bits) & 1 ? -1.0 : 1.0;
    fr += lean.cr[k] * sign;
    if constexpr (Complex) fi += lean.ci[k] * sign;
  }
}

// Rows [begin, end) of columns k (and k + 1 when B = 2); d0 is real or (re, im) pairs, of which only re is read.
template <bool Complex, int B, typename Group>
static void lean_rows(const double* x, double* y, const double* d0, int d0_stride, const uint8_t* states,
                      const Group* group, size_t k, int64_t begin, int64_t end) {
  const size_t n = static_cast<size_t>(lean.n);
  const int32_t* start = lean.start.data();
  const int32_t* src = lean.src.data();
  uint64_t state[8];  // up to 64 packed bytes per state
  for (int64_t t = begin; t < end; ++t) {
    std::memset(state, 0, sizeof(state));
    std::memcpy(state, states + static_cast<size_t>(t) * lean.bytes, lean.bytes);
    const double diag = d0[static_cast<size_t>(t) * d0_stride];
    double re[B], im[B];
    for (int b = 0; b < B; ++b) {
      if constexpr (Complex) {
        re[b] = diag * x[2 * ((k + b) * n + t)];
        im[b] = diag * x[2 * ((k + b) * n + t) + 1];
      } else {
        re[b] = diag * x[(k + b) * n + t];
        im[b] = 0.0;
      }
    }
    for (int32_t e = start[t], stop = start[t + 1]; e < stop; ++e) {
      double fr, fi;
      lean_factor<Complex>(state, group[e], fr, fi);
      const size_t s = static_cast<size_t>(src[e]);
      for (int b = 0; b < B; ++b) {
        if constexpr (Complex) {
          const double* v = x + 2 * ((k + b) * n + s);
          re[b] += fr * v[0] - fi * v[1];
          im[b] += fr * v[1] + fi * v[0];
        } else {
          re[b] += fr * x[(k + b) * n + s];
        }
      }
    }
    for (int b = 0; b < B; ++b) {
      if constexpr (Complex) {
        y[2 * ((k + b) * n + t)] = re[b];
        y[2 * ((k + b) * n + t) + 1] = im[b];
      } else {
        y[(k + b) * n + t] = re[b];
      }
    }
  }
}

template <bool Complex, typename Group>
static void lean_apply(const double* x, double* y, const double* d0, int d0_stride, const uint8_t* states,
                       const Group* group, size_t columns) {
  const int64_t n = lean.n;
  const int64_t blocks = (n + kBlock - 1) / kBlock;
  std::atomic<int64_t> next{0};
  op.pool->run([&] {
    for (int64_t b; (b = next.fetch_add(1, std::memory_order_relaxed)) < blocks;) {
      int64_t begin = b * kBlock, end = std::min(n, begin + kBlock);
      for (size_t k = 0; k < columns; k += 2) {
        if (columns - k >= 2) {
          lean_rows<Complex, 2>(x, y, d0, d0_stride, states, group, k, begin, end);
        } else {
          lean_rows<Complex, 1>(x, y, d0, d0_stride, states, group, k, begin, end);
        }
      }
    }
  });
}

// y = H x from the lean operator, the diagonal d0 (n, float64 or complex128, real part read) and the packed
// states (n, bytes) uint8, both the solve's own arrays. A float64 x reads only the coefficients' real parts.
static ffi::Error LeanImpl(ffi::AnyBuffer x, ffi::AnyBuffer d0, ffi::AnyBuffer states,
                           ffi::Result<ffi::AnyBuffer> y) {
  auto begin = std::chrono::steady_clock::now();
  std::lock_guard<std::mutex> lock(op_mutex);
  if (lean.n == 0) return ffi::Error::Internal("CpuPairsLean: no operator loaded (CpuPairsLeanLoad)");
  bool complex = x.element_type() == ffi::DataType::C128;
  if (!complex && x.element_type() != ffi::DataType::F64) {
    return ffi::Error::InvalidArgument("CpuPairsLean: vec must be float64 or complex128");
  }
  if (y->element_type() != x.element_type() || y->size_bytes() != x.size_bytes()) {
    return ffi::Error::InvalidArgument("CpuPairsLean: the output must match vec");
  }
  size_t n = static_cast<size_t>(lean.n);
  if (x.element_count() == 0 || x.element_count() % n != 0) {
    return ffi::Error::InvalidArgument("CpuPairsLean: vec's last axis must be the operator's " + std::to_string(n));
  }
  bool d0_complex = d0.element_type() == ffi::DataType::C128;
  if ((!d0_complex && d0.element_type() != ffi::DataType::F64) || d0.element_count() != n) {
    return ffi::Error::InvalidArgument("CpuPairsLean: d0 must be n float64 or complex128");
  }
  if (states.element_type() != ffi::DataType::U8 || states.element_count() != n * lean.bytes ||
      lean.bytes > 64) {
    return ffi::Error::InvalidArgument("CpuPairsLean: states must be (n, bytes) uint8, bytes <= 64");
  }
  size_t columns = x.element_count() / n;
  auto* in = static_cast<const double*>(x.untyped_data());
  auto* out = static_cast<double*>(y->untyped_data());
  auto* diag = static_cast<const double*>(d0.untyped_data());
  auto* packed = static_cast<const uint8_t*>(states.untyped_data());
  int stride = d0_complex ? 2 : 1;
  bool narrow = !lean.group8.empty() || lean.src.empty();
  if (complex) {
    if (narrow) {
      lean_apply<true>(in, out, diag, stride, packed, lean.group8.data(), columns);
    } else {
      lean_apply<true>(in, out, diag, stride, packed, lean.group16.data(), columns);
    }
  } else {
    if (narrow) {
      lean_apply<false>(in, out, diag, stride, packed, lean.group8.data(), columns);
    } else {
      lean_apply<false>(in, out, diag, stride, packed, lean.group16.data(), columns);
    }
  }
  double seconds = std::chrono::duration<double>(std::chrono::steady_clock::now() - begin).count();
  lean.stats[kCalls] += 1;
  lean.stats[kColumns] += static_cast<double>(columns);
  lean.stats[kHandler] += seconds;
  if (columns <= 2) {
    lean.stats[columns == 1 ? kCalls1 : kCalls2] += 1;
    lean.stats[columns == 1 ? kSeconds1 : kSeconds2] += seconds;
  }
  return ffi::Error::Success();
}

XLA_FFI_DEFINE_HANDLER_SYMBOL(CpuPairsLean, LeanImpl,
                              ffi::Ffi::Bind()
                                  .Arg<ffi::AnyBuffer>()
                                  .Arg<ffi::AnyBuffer>()
                                  .Arg<ffi::AnyBuffer>()
                                  .Ret<ffi::AnyBuffer>());
