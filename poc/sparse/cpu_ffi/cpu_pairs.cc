// XLA FFI handlers applying the "pairs" operator row by row on the CPU, for poc/sparse/cpu_pairs.py: native
// float64, one pass over each row's entries for up to two columns, rows in blocks pulled by a persistent thread
// pool. No scatter, so no write conflicts. CpuPairs stores mlx_fixed.py's row layout, a factor per entry;
// CpuPairsLean stores a source and an X group per entry and recomputes the factor from the row's state bits,
// reading the diagonal and the states from the solve's own arrays, or, coded, a 1-2 B index into the distinct
// factors. poc/sparse/mlx-pairs.md, sections 20-22.

#include <algorithm>
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstdint>
#include <cstring>
#include <functional>
#include <mutex>
#include <string>
#include <thread>
#include <unordered_set>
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
static std::mutex op_mutex;
static Pool* pool = nullptr;      // leaked on purpose: joining at exit would wait on idle workers
constexpr int64_t kBlock = 4096;  // rows per block pulled from the shared counter

// Makes the pool on the first load, or again when the thread count changes; threads <= 0: every hardware thread.
static void ensure_pool(int64_t threads) {
  int want = threads > 0 ? static_cast<int>(threads) : static_cast<int>(std::thread::hardware_concurrency());
  if (pool == nullptr || pool->size() != want) pool = new Pool(std::max(want, 1));
}

// Calls fn(begin, end) for every block of rows [0, n), the blocks shared out over the pool.
template <typename Fn>
static void for_blocks(int64_t n, const Fn& fn) {
  const int64_t blocks = (n + kBlock - 1) / kBlock;
  std::atomic<int64_t> next{0};
  pool->run([&] {
    for (int64_t b; (b = next.fetch_add(1, std::memory_order_relaxed)) < blocks;) {
      fn(b * kBlock, std::min(n, (b + 1) * kBlock));
    }
  });
}

// Checks x against y and the operator's n; sets columns, or returns the error.
static ffi::Error check_vec(const char* name, size_t n, const ffi::AnyBuffer& x, const ffi::AnyBuffer& y,
                            size_t& columns) {
  std::string who(name);
  if (n == 0) return ffi::Error::Internal(who + ": no operator loaded");
  if (x.element_type() != ffi::DataType::C128 && x.element_type() != ffi::DataType::F64) {
    return ffi::Error::InvalidArgument(who + ": vec must be float64 or complex128");
  }
  if (y.element_type() != x.element_type() || y.size_bytes() != x.size_bytes()) {
    return ffi::Error::InvalidArgument(who + ": the output must match vec");
  }
  if (x.element_count() == 0 || x.element_count() % n != 0) {
    return ffi::Error::InvalidArgument(who + ": vec's last axis must be the operator's " + std::to_string(n));
  }
  columns = x.element_count() / n;
  return ffi::Error::Success();
}

static void record(double* stats, size_t columns, std::chrono::steady_clock::time_point begin) {
  double seconds = std::chrono::duration<double>(std::chrono::steady_clock::now() - begin).count();
  stats[kCalls] += 1;
  stats[kColumns] += static_cast<double>(columns);
  stats[kHandler] += seconds;
  if (columns <= 2) {
    stats[columns == 1 ? kCalls1 : kCalls2] += 1;
    stats[columns == 1 ? kSeconds1 : kSeconds2] += seconds;
  }
}

// ---- CpuPairs ----

struct Operator {
  int32_t n = 0;
  std::vector<int32_t> start, src;  // n + 1 row pointers; per entry
  std::vector<double> fr, fi;       // each entry's factor, real and imaginary parts
  double stats[kStats] = {};
};
static Operator op;

// Copies the operator: start (n + 1), src, fr, fi (entries each). Clears the stats.
extern "C" int64_t CpuPairsLoad(int64_t n, int64_t entries, const int32_t* start, const int32_t* src,
                                const double* fr, const double* fi, int64_t threads) {
  std::lock_guard<std::mutex> lock(op_mutex);
  if (n <= 0 || n > INT32_MAX || entries <= 0) return -1;
  op.n = static_cast<int32_t>(n);
  op.start.assign(start, start + n + 1);
  op.src.assign(src, src + entries);
  op.fr.assign(fr, fr + entries);
  op.fi.assign(fi, fi + entries);
  ensure_pool(threads);
  std::fill(op.stats, op.stats + kStats, 0.0);
  op.stats[kThreads] = pool->size();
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
  const int32_t* src = op.src.data();
  const double* fr = op.fr.data();
  const double* fi = op.fi.data();
  for (int64_t t = begin; t < end; ++t) {
    double re[B] = {}, im[B] = {};
    for (int32_t e = start[t], stop = start[t + 1]; e < stop; ++e) {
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
  for_blocks(op.n, [&](int64_t begin, int64_t end) {
    for (size_t k = 0; k < columns; k += 2) {
      if (columns - k >= 2) {
        rows<Complex, 2>(x, y, k, begin, end);
      } else {
        rows<Complex, 1>(x, y, k, begin, end);
      }
    }
  });
}

// y = H x for x of shape (..., n), float64 or complex128. A float64 x uses only the factors' real parts: the real
// part of the complex product, bit-identical to it whenever the factors are real (no FMA contraction).
static ffi::Error PairsImpl(ffi::AnyBuffer x, ffi::Result<ffi::AnyBuffer> y) {
  auto begin = std::chrono::steady_clock::now();
  std::lock_guard<std::mutex> lock(op_mutex);
  size_t columns = 0;
  if (auto error = check_vec("CpuPairs", op.n, x, *y, columns); error.failure()) return error;
  auto* in = static_cast<const double*>(x.untyped_data());
  auto* out = static_cast<double*>(y->untyped_data());
  if (x.element_type() == ffi::DataType::C128) {
    apply<true>(in, out, columns);
  } else {
    apply<false>(in, out, columns);
  }
  record(op.stats, columns, begin);
  return ffi::Error::Success();
}

XLA_FFI_DEFINE_HANDLER_SYMBOL(CpuPairs, PairsImpl, ffi::Ffi::Bind().Arg<ffi::AnyBuffer>().Ret<ffi::AnyBuffer>());

// ---- CpuPairsLean ----

struct Lean {
  int32_t n = 0;
  int32_t bytes = 0;            // packed bytes per state
  std::vector<int32_t> start;   // n + 1 row pointers
  std::vector<int32_t> src;     // per entry
  std::vector<uint8_t> idx8;    // per entry, one of the two: an X group, or once coded a factor's index in tr, ti
  std::vector<uint16_t> idx16;
  bool coded = false;
  std::vector<double> tr, ti;   // the distinct factors, sorted by their bits
  std::vector<int32_t> koff;    // groups + 1: each group's Z terms
  std::vector<uint64_t> z;      // per term, `words` words: the state's packed bytes, zero-padded
  std::vector<double> cr, ci;   // per term
  int words = 0;
  int prefetch = 0;             // entries ahead whose x is prefetched; 0 for none
  double stats[kStats] = {};
};
static Lean lean;

static inline int lean_index(int64_t e) { return lean.idx8.empty() ? lean.idx16[e] : lean.idx8[e]; }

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

static inline void load_state(const uint8_t* states, int64_t t, uint64_t* state) {
  std::memset(state, 0, 8 * sizeof(uint64_t));
  std::memcpy(state, states + static_cast<size_t>(t) * lean.bytes, lean.bytes);
}

// Lays out `pairs` transitions (i, j, group; group uint8 when wide == 1, else uint16) by row, dropping those whose
// factor at i, from the packed states (n, bytes), is exactly zero: each row's pairs as i in pair order, then as
// j, so (source, group) per entry. Also copies koff (groups + 1), the Z masks z (terms x bytes, uint8) and the
// coefficients cr, ci (terms). Clears the stats and any codes. Returns the pairs kept, or -1 on bad arguments.
extern "C" int64_t CpuPairsLeanLoad(int64_t n, int64_t pairs, int64_t groups, int64_t bytes, const int32_t* i,
                                    const int32_t* j, const void* group, int64_t wide, const int32_t* koff,
                                    const uint8_t* z, const double* cr, const double* ci, const uint8_t* states,
                                    int64_t threads) {
  std::lock_guard<std::mutex> lock(op_mutex);
  if (n <= 0 || n > INT32_MAX || pairs < 0 || 2 * pairs > INT32_MAX || groups <= 0 || groups > 65536 ||
      bytes <= 0 || bytes > 64 || (wide != 1 && wide != 2) || (wide == 1 && groups > 256)) {
    return -1;
  }
  lean.n = static_cast<int32_t>(n);
  lean.bytes = static_cast<int32_t>(bytes);
  lean.words = static_cast<int>((bytes + 7) / 8);
  lean.coded = false;
  lean.tr.clear();
  lean.ti.clear();
  lean.koff.assign(koff, koff + groups + 1);
  int64_t terms = koff[groups];
  lean.z.assign(static_cast<size_t>(terms) * lean.words, 0);
  for (int64_t k = 0; k < terms; ++k) std::memcpy(&lean.z[k * lean.words], z + k * bytes, bytes);
  lean.cr.assign(cr, cr + terms);
  lean.ci.assign(ci, ci + terms);
  ensure_pool(threads);
  auto group_of = [&](int64_t p) -> int {
    return wide == 1 ? static_cast<const uint8_t*>(group)[p] : static_cast<const uint16_t*>(group)[p];
  };
  std::vector<uint8_t> keep(pairs);
  for_blocks(pairs, [&](int64_t begin, int64_t end) {
    uint64_t state[8];
    for (int64_t p = begin; p < end; ++p) {
      double fr, fi;
      load_state(states, i[p], state);
      lean_factor<true>(state, group_of(p), fr, fi);
      keep[p] = fr != 0.0 || fi != 0.0;
    }
  });
  lean.start.assign(n + 1, 0);
  int64_t kept = 0;
  for (int64_t p = 0; p < pairs; ++p) {
    if (!keep[p]) continue;
    ++kept;
    ++lean.start[i[p] + 1];
    ++lean.start[j[p] + 1];
  }
  for (int64_t t = 0; t < n; ++t) lean.start[t + 1] += lean.start[t];
  const int64_t entries = 2 * kept;
  lean.src.resize(entries);
  lean.idx8.clear();
  lean.idx16.clear();
  if (wide == 1) {
    lean.idx8.resize(entries);
  } else {
    lean.idx16.resize(entries);
  }
  std::vector<int32_t> cursor(lean.start.begin(), lean.start.end() - 1);
  auto place = [&](const int32_t* row, const int32_t* other) {
    for (int64_t p = 0; p < pairs; ++p) {
      if (!keep[p]) continue;
      int32_t e = cursor[row[p]]++;
      lean.src[e] = other[p];
      if (wide == 1) {
        lean.idx8[e] = static_cast<uint8_t>(group_of(p));
      } else {
        lean.idx16[e] = static_cast<uint16_t>(group_of(p));
      }
    }
  };
  place(i, j);
  place(j, i);
  std::fill(lean.stats, lean.stats + kStats, 0.0);
  lean.stats[kThreads] = pool->size();
  return kept;
}

extern "C" void CpuPairsLeanStats(double* out) {
  std::lock_guard<std::mutex> lock(op_mutex);
  std::copy(lean.stats, lean.stats + kStats, out);
}

extern "C" void CpuPairsLeanPrefetch(int64_t distance) {
  std::lock_guard<std::mutex> lock(op_mutex);
  lean.prefetch = static_cast<int>(std::max<int64_t>(distance, 0));
}

struct FactorKey {
  uint64_t r, i;
  bool operator==(const FactorKey& o) const { return r == o.r && i == o.i; }
  bool operator<(const FactorKey& o) const { return r != o.r ? r < o.r : i < o.i; }
};
struct FactorHash {
  size_t operator()(const FactorKey& k) const {
    return static_cast<size_t>((k.r * 0x9E3779B97F4A7C15ull) ^ (k.i + 0x632BE59BD9B4E019ull + (k.r << 6)));
  }
};

static inline FactorKey factor_key(const uint64_t* state, int g) {
  double fr, fi;
  lean_factor<true>(state, g, fr, fi);
  FactorKey key;
  std::memcpy(&key.r, &fr, 8);
  std::memcpy(&key.i, &fi, 8);
  return key;
}

// Replaces each entry's group by the index of its factor among the operator's distinct ones, recomputed once
// from the packed states (n, bytes) as the matvec would; the matvec then reads neither states nor Z terms.
// Returns the distinct count; -1 when there are more than max_codes (<= 65536), leaving the groups in place.
extern "C" int64_t CpuPairsLeanCode(const uint8_t* states, int64_t max_codes) {
  std::lock_guard<std::mutex> lock(op_mutex);
  if (lean.n == 0 || lean.coded || max_codes <= 0 || max_codes > 65536) return -2;
  std::mutex merge;
  std::unordered_set<FactorKey, FactorHash> all;
  std::atomic<bool> over{false};
  for_blocks(lean.n, [&](int64_t begin, int64_t end) {
    if (over) return;
    std::unordered_set<FactorKey, FactorHash> seen;
    uint64_t state[8];
    for (int64_t t = begin; t < end; ++t) {
      load_state(states, t, state);
      for (int32_t e = lean.start[t]; e < lean.start[t + 1]; ++e) seen.insert(factor_key(state, lean_index(e)));
    }
    std::lock_guard<std::mutex> lock(merge);
    all.insert(seen.begin(), seen.end());
    if (static_cast<int64_t>(all.size()) > max_codes) over = true;
  });
  if (over) return -1;
  std::vector<FactorKey> keys(all.begin(), all.end());
  std::sort(keys.begin(), keys.end());
  lean.tr.resize(keys.size());
  lean.ti.resize(keys.size());
  for (size_t c = 0; c < keys.size(); ++c) {
    std::memcpy(&lean.tr[c], &keys[c].r, 8);
    std::memcpy(&lean.ti[c], &keys[c].i, 8);
  }
  const bool narrow = keys.size() <= 256;
  std::vector<uint8_t> code8(narrow ? lean.src.size() : 0);
  std::vector<uint16_t> code16(narrow ? 0 : lean.src.size());
  for_blocks(lean.n, [&](int64_t begin, int64_t end) {
    uint64_t state[8];
    for (int64_t t = begin; t < end; ++t) {
      load_state(states, t, state);
      for (int32_t e = lean.start[t]; e < lean.start[t + 1]; ++e) {
        auto c = std::lower_bound(keys.begin(), keys.end(), factor_key(state, lean_index(e))) - keys.begin();
        if (narrow) {
          code8[e] = static_cast<uint8_t>(c);
        } else {
          code16[e] = static_cast<uint16_t>(c);
        }
      }
    }
  });
  lean.idx8.swap(code8);
  lean.idx16.swap(code16);
  lean.coded = true;
  return static_cast<int64_t>(keys.size());
}

// Rows [begin, end) of columns k (and k + 1 when B = 2); d0 is real or (re, im) pairs, of which only re is read.
// Coded: index holds factor codes into tr, ti; else X groups, the factor recomputed from the row's state.
template <bool Complex, int B, bool Coded, bool Prefetch, typename Index>
static void lean_rows(const double* x, double* y, const double* d0, int d0_stride, const uint8_t* states,
                      const Index* index, size_t k, int64_t begin, int64_t end) {
  const size_t n = static_cast<size_t>(lean.n);
  const int32_t* start = lean.start.data();
  const int32_t* src = lean.src.data();
  const double* tr = lean.tr.data();
  const double* ti = lean.ti.data();
  const int64_t entries = static_cast<int64_t>(lean.src.size());
  const int ahead = lean.prefetch;
  constexpr int kWide = Complex ? 2 : 1;
  uint64_t state[8];  // up to 64 packed bytes per state
  for (int64_t t = begin; t < end; ++t) {
    if constexpr (!Coded) load_state(states, t, state);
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
      if constexpr (Prefetch) {
        if (e + ahead < entries) {
          const size_t p = static_cast<size_t>(src[e + ahead]);
          for (int b = 0; b < B; ++b) __builtin_prefetch(x + kWide * ((k + b) * n + p));
        }
      }
      double fr, fi;
      if constexpr (Coded) {
        fr = tr[index[e]];
        fi = Complex ? ti[index[e]] : 0.0;
      } else {
        lean_factor<Complex>(state, index[e], fr, fi);
      }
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

template <bool Complex, bool Coded, bool Prefetch, typename Index>
static void lean_apply(const double* x, double* y, const double* d0, int d0_stride, const uint8_t* states,
                       const Index* index, size_t columns) {
  for_blocks(lean.n, [&](int64_t begin, int64_t end) {
    for (size_t k = 0; k < columns; k += 2) {
      if (columns - k >= 2) {
        lean_rows<Complex, 2, Coded, Prefetch>(x, y, d0, d0_stride, states, index, k, begin, end);
      } else {
        lean_rows<Complex, 1, Coded, Prefetch>(x, y, d0, d0_stride, states, index, k, begin, end);
      }
    }
  });
}

template <bool Complex, bool Coded, typename Index>
static void lean_go(const double* x, double* y, const double* d0, int d0_stride, const uint8_t* states,
                    const Index* index, size_t columns) {
  if (lean.prefetch > 0) {
    lean_apply<Complex, Coded, true>(x, y, d0, d0_stride, states, index, columns);
  } else {
    lean_apply<Complex, Coded, false>(x, y, d0, d0_stride, states, index, columns);
  }
}

template <bool Complex, typename Index>
static void lean_dispatch(const double* x, double* y, const double* d0, int d0_stride, const uint8_t* states,
                          const Index* index, size_t columns) {
  if (lean.coded) {
    lean_go<Complex, true>(x, y, d0, d0_stride, states, index, columns);
  } else {
    lean_go<Complex, false>(x, y, d0, d0_stride, states, index, columns);
  }
}

// y = H x from the lean operator, the diagonal d0 (n, float64 or complex128, real part read) and the packed
// states (n, bytes) uint8, both the solve's own arrays. A float64 x reads only the factors' real parts.
static ffi::Error LeanImpl(ffi::AnyBuffer x, ffi::AnyBuffer d0, ffi::AnyBuffer states,
                           ffi::Result<ffi::AnyBuffer> y) {
  auto begin = std::chrono::steady_clock::now();
  std::lock_guard<std::mutex> lock(op_mutex);
  size_t columns = 0;
  if (auto error = check_vec("CpuPairsLean", lean.n, x, *y, columns); error.failure()) return error;
  const size_t n = static_cast<size_t>(lean.n);
  bool d0_complex = d0.element_type() == ffi::DataType::C128;
  if ((!d0_complex && d0.element_type() != ffi::DataType::F64) || d0.element_count() != n) {
    return ffi::Error::InvalidArgument("CpuPairsLean: d0 must be n float64 or complex128");
  }
  if (states.element_type() != ffi::DataType::U8 || states.element_count() != n * lean.bytes) {
    return ffi::Error::InvalidArgument("CpuPairsLean: states must be (n, bytes) uint8");
  }
  auto* in = static_cast<const double*>(x.untyped_data());
  auto* out = static_cast<double*>(y->untyped_data());
  auto* diag = static_cast<const double*>(d0.untyped_data());
  auto* packed = static_cast<const uint8_t*>(states.untyped_data());
  int stride = d0_complex ? 2 : 1;
  bool complex = x.element_type() == ffi::DataType::C128;
  bool narrow = lean.idx16.empty();
  if (complex && narrow) {
    lean_dispatch<true>(in, out, diag, stride, packed, lean.idx8.data(), columns);
  } else if (complex) {
    lean_dispatch<true>(in, out, diag, stride, packed, lean.idx16.data(), columns);
  } else if (narrow) {
    lean_dispatch<false>(in, out, diag, stride, packed, lean.idx8.data(), columns);
  } else {
    lean_dispatch<false>(in, out, diag, stride, packed, lean.idx16.data(), columns);
  }
  record(lean.stats, columns, begin);
  return ffi::Error::Success();
}

XLA_FFI_DEFINE_HANDLER_SYMBOL(CpuPairsLean, LeanImpl,
                              ffi::Ffi::Bind()
                                  .Arg<ffi::AnyBuffer>()
                                  .Arg<ffi::AnyBuffer>()
                                  .Arg<ffi::AnyBuffer>()
                                  .Ret<ffi::AnyBuffer>());
