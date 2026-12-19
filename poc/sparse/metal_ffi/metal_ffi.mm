// XLA FFI handlers running Metal kernels on XLA's own CPU buffers: MetalNegate for poc/sparse/metal_ffi.py,
// MetalPairs (the fixed-point "pairs" matvec) for poc/sparse/metal_pairs.py.
//
// Apple silicon's unified memory makes an XLA CPU buffer and a Metal shared buffer the same physical memory,
// so newBufferWithBytesNoCopy can wrap XLA's input and output in place, with no copy either way. MetalNegate's
// kernel is a stand-in: it negates each float64 by flipping its sign bit, which is exact and checkable bit for
// bit. poc/sparse/mlx-pairs.md, sections 18 and 19.

#import <Foundation/Foundation.h>
#import <Metal/Metal.h>

#include <mach/mach.h>
#include <mach/mach_vm.h>
#include <sys/mman.h>
#include <unistd.h>

#include <chrono>
#include <cstdint>
#include <cstring>
#include <map>
#include <algorithm>
#include <mutex>
#include <string>
#include <unordered_map>
#include <unordered_set>

#include "xla/ffi/api/ffi.h"

namespace ffi = xla::ffi;

static const char* kSource = R"(
#include <metal_stdlib>
using namespace metal;
kernel void negate_f64(device const uint* x [[buffer(0)]], device uint* y [[buffer(1)]],
                       constant uint& n [[buffer(2)]], uint t [[thread_position_in_grid]]) {
    if (t >= n) return;
    y[2 * t] = x[2 * t];
    y[2 * t + 1] = x[2 * t + 1] ^ 0x80000000u;
}
)";

struct MetalState {
  id<MTLDevice> device = nil;
  id<MTLCommandQueue> queue = nil;
  id<MTLComputePipelineState> pipeline = nil;
  std::string error;
};

static MetalState& metal() {
  static MetalState state;
  static std::once_flag once;
  std::call_once(once, [] {
    @autoreleasepool {
      state.device = MTLCreateSystemDefaultDevice();
      if (state.device == nil) {
        state.error = "MTLCreateSystemDefaultDevice() returned nil: no Metal device";
        return;
      }
      NSError* err = nil;
      id<MTLLibrary> library = [state.device newLibraryWithSource:@(kSource) options:nil error:&err];
      if (library == nil) {
        state.error = std::string("newLibraryWithSource: ") + err.localizedDescription.UTF8String;
        return;
      }
      id<MTLFunction> fn = [library newFunctionWithName:@"negate_f64"];
      state.pipeline = [state.device newComputePipelineStateWithFunction:fn error:&err];
      if (state.pipeline == nil) {
        state.error = std::string("newComputePipelineState: ") + err.localizedDescription.UTF8String;
        return;
      }
      state.queue = [state.device newCommandQueue];
    }
  });
  return state;
}

// The VM object backing p and p's offset within it; false if unknown. Ids are recycled once an object is freed,
// so a match proves the same memory only while something holds the old object (MetalFfiRemapTest). The
// offset, unlike the map entry's start, survives the kernel splitting or merging entries around p.
static bool backing(void* p, uint64_t& object, uint64_t& offset) {
  for (natural_t depth = 0;; ++depth) {
    mach_vm_address_t addr = reinterpret_cast<mach_vm_address_t>(p);
    mach_vm_size_t size = 0;
    natural_t d = depth;
    vm_region_submap_info_data_64_t info;
    mach_msg_type_number_t count = VM_REGION_SUBMAP_INFO_COUNT_64;
    if (mach_vm_region_recurse(mach_task_self(), &addr, &size, &d, reinterpret_cast<vm_region_recurse_info_t>(&info),
                               &count) != KERN_SUCCESS ||
        addr > reinterpret_cast<mach_vm_address_t>(p)) {
      return false;
    }
    if (info.is_submap) continue;
    object = info.object_id;
    offset = info.offset + (reinterpret_cast<mach_vm_address_t>(p) - addr);
    return object != 0;
  }
}

// backing()'s object for p, 0 if unknown: exported so metal_ffi.py can watch ids across remaps.
extern "C" uint64_t MetalFfiObject(void* p) {
  uint64_t object = 0, offset = 0;
  return backing(p, object, offset) ? object : 0;
}

// Wrapped buffers kept across calls, keyed by address and size (XLA reuses one address for a (N,) and a (2, N)
// result), reused only while the same VM object and offset back it.
// Least recently used goes first: each entry pins its pages, freed by XLA or not.
struct Wrapped {
  size_t bytes;
  uint64_t object;
  uint64_t offset;
  uint64_t used;
  id<MTLBuffer> buffer;
};
static std::mutex cache_mutex;
static std::map<std::pair<uintptr_t, size_t>, Wrapped> cache;
static uint64_t clock_tick = 0;
constexpr size_t kCacheEntries = 16;

// outcome: 1 hit; 0 not cached; -1 another VM object; -2 another offset; -4 object unknown. (-3, another size,
// is retired: the size is part of the key.)
static id<MTLBuffer> wrap_cached(id<MTLDevice> device, void* p, size_t bytes, int& outcome) {
  uint64_t object = 0, offset = 0;
  bool known = backing(p, object, offset);
  std::lock_guard<std::mutex> lock(cache_mutex);
  std::pair<uintptr_t, size_t> key{reinterpret_cast<uintptr_t>(p), bytes};
  auto it = cache.find(key);
  if (!known) {
    outcome = -4;
  } else if (it == cache.end()) {
    outcome = 0;
  } else if (it->second.object != object) {
    outcome = -1;
  } else if (it->second.offset != offset) {
    outcome = -2;
  } else {
    outcome = 1;
    it->second.used = ++clock_tick;
    return it->second.buffer;
  }
  if (it != cache.end()) cache.erase(it);
  id<MTLBuffer> buffer = [device newBufferWithBytesNoCopy:p length:bytes options:MTLResourceStorageModeShared
                                              deallocator:nil];
  if (known && buffer != nil) {
    if (cache.size() >= kCacheEntries) {
      auto oldest = cache.begin();
      for (auto e = cache.begin(); e != cache.end(); ++e) {
        if (e->second.used < oldest->second.used) oldest = e;
      }
      cache.erase(oldest);
    }
    cache[key] = Wrapped{bytes, object, offset, ++clock_tick, buffer};
  }
  return buffer;
}

// Runs the kernel on n float64s; an empty string on success.
static std::string dispatch(MetalState& m, id<MTLBuffer> bx, id<MTLBuffer> by, uint32_t n, double& gpu) {
  id<MTLCommandBuffer> cb = [m.queue commandBuffer];
  id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
  [enc setComputePipelineState:m.pipeline];
  [enc setBuffer:bx offset:0 atIndex:0];
  [enc setBuffer:by offset:0 atIndex:1];
  [enc setBytes:&n length:sizeof(n) atIndex:2];
  [enc dispatchThreads:MTLSizeMake(n, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
  [enc endEncoding];
  [cb commit];
  [cb waitUntilCompleted];
  if (cb.status != MTLCommandBufferStatusCompleted) {
    return std::string("command buffer failed: ") +
           (cb.error ? cb.error.localizedDescription.UTF8String : "no error object");
  }
  gpu = cb.GPUEndTime - cb.GPUStartTime;
  return "";
}

// The cache's hazard on memory this function owns: apply the kernel to `in` through the cache, map fresh pages
// holding other values over it, and apply it through the cache again. result = [first and second calls' input
// outcomes (wrap_cached's), second output correct, VM objects equal]. Returns 0; -1 without a device, -2 if
// mmap fails, -3 if a dispatch fails.
extern "C" int64_t MetalFfiRemapTest(double* result) {
  MetalState& m = metal();
  if (!m.error.empty()) return -1;
  size_t bytes = 64 * static_cast<size_t>(getpagesize());
  uint32_t n = static_cast<uint32_t>(bytes / 8);
  int prot = PROT_READ | PROT_WRITE, flags = MAP_ANON | MAP_PRIVATE;
  auto* in = static_cast<double*>(mmap(nullptr, bytes, prot, flags, -1, 0));
  auto* out = static_cast<double*>(mmap(nullptr, bytes, prot, flags, -1, 0));
  if (in == MAP_FAILED || out == MAP_FAILED) return -2;
  int64_t status = 0;
  @autoreleasepool {
    int first = 0, second = 0, hit = 0;
    uint64_t before = 0, after = 0, offset = 0;
    double gpu = 0.0;
    for (uint32_t k = 0; k < n; ++k) in[k] = 1.0;
    id<MTLBuffer> bx = wrap_cached(m.device, in, bytes, first);
    id<MTLBuffer> by = wrap_cached(m.device, out, bytes, hit);
    backing(in, before, offset);
    if (!dispatch(m, bx, by, n, gpu).empty()) status = -3;
    bx = nil;
    if (mmap(in, bytes, prot, flags | MAP_FIXED, -1, 0) == MAP_FAILED) status = -2;
    for (uint32_t k = 0; k < n; ++k) in[k] = 2.0;
    backing(in, after, offset);
    bx = wrap_cached(m.device, in, bytes, second);
    by = wrap_cached(m.device, out, bytes, hit);
    if (!dispatch(m, bx, by, n, gpu).empty()) status = -3;
    bool correct = true;
    for (uint32_t k = 0; k < n && correct; ++k) correct = out[k] == -2.0;
    result[0] = first;
    result[1] = second;
    result[2] = correct ? 1.0 : 0.0;
    result[3] = before == after ? 1.0 : 0.0;
  }
  {
    std::lock_guard<std::mutex> lock(cache_mutex);
    cache.erase({reinterpret_cast<uintptr_t>(in), bytes});
    cache.erase({reinterpret_cast<uintptr_t>(out), bytes});
  }
  munmap(in, bytes);
  munmap(out, bytes);
  return status;
}

// info = [handler s, GPU s, input address mod page, output mod page, wrap s, submit-to-complete s, input
// address, output address, input and output cache outcomes (wrap_cached's), input and output VM objects].
// nocopy: 1 wraps XLA's buffers in place, 0 copies through Metal buffers, 2 (probe) copies on the CPU, no GPU,
// 3 wraps in place through the cache.
static ffi::Error NegateImpl(ffi::AnyBuffer x, ffi::Result<ffi::AnyBuffer> y,
                             ffi::Result<ffi::Buffer<ffi::F64>> info, int64_t nocopy) {
  auto start = std::chrono::steady_clock::now();
  size_t bytes = x.size_bytes();
  if (bytes != y->size_bytes() || bytes % 8 != 0 || bytes / 8 > UINT32_MAX) {
    return ffi::Error::InvalidArgument("input and output must be the same whole number of float64s");
  }
  if (info->element_count() != 12) return ffi::Error::InvalidArgument("info must hold 12 float64s");
  double* report = info->typed_data();
  size_t page = static_cast<size_t>(getpagesize());
  void* in = x.untyped_data();
  void* out = y->untyped_data();
  report[2] = static_cast<double>(reinterpret_cast<uintptr_t>(in) % page);
  report[3] = static_cast<double>(reinterpret_cast<uintptr_t>(out) % page);
  report[6] = static_cast<double>(reinterpret_cast<uintptr_t>(in));
  report[7] = static_cast<double>(reinterpret_cast<uintptr_t>(out));
  report[4] = report[5] = report[8] = report[9] = 0.0;
  uint64_t object = 0, offset = 0;
  report[10] = backing(in, object, offset) ? static_cast<double>(object) : -1.0;
  report[11] = backing(out, object, offset) ? static_cast<double>(object) : -1.0;
  if (nocopy == 2) {
    std::memcpy(out, in, bytes);
    report[1] = 0.0;
    report[0] = std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count();
    return ffi::Error::Success();
  }
  MetalState& m = metal();
  if (!m.error.empty()) return ffi::Error::Internal(m.error);
  @autoreleasepool {
    auto wrap_start = std::chrono::steady_clock::now();
    id<MTLBuffer> bx = nil;
    id<MTLBuffer> by = nil;
    if (nocopy != 0) {
      // A no-copy buffer must start on a page and span whole pages; nothing is assumed past the allocation.
      if (report[2] != 0 || report[3] != 0 || bytes % page != 0) {
        return ffi::Error::InvalidArgument("no-copy needs page-aligned buffers spanning whole pages: in mod page " +
                                           std::to_string(static_cast<size_t>(report[2])) + ", out mod page " +
                                           std::to_string(static_cast<size_t>(report[3])) + ", bytes mod page " +
                                           std::to_string(bytes % page));
      }
      if (nocopy == 3) {
        int hx = 0, hy = 0;
        bx = wrap_cached(m.device, in, bytes, hx);
        by = wrap_cached(m.device, out, bytes, hy);
        report[8] = hx;
        report[9] = hy;
      } else {
        bx = [m.device newBufferWithBytesNoCopy:in length:bytes options:MTLResourceStorageModeShared
                                    deallocator:nil];
        by = [m.device newBufferWithBytesNoCopy:out length:bytes options:MTLResourceStorageModeShared
                                    deallocator:nil];
      }
    } else {
      bx = [m.device newBufferWithBytes:in length:bytes options:MTLResourceStorageModeShared];
      by = [m.device newBufferWithLength:bytes options:MTLResourceStorageModeShared];
    }
    if (bx == nil || by == nil) return ffi::Error::Internal("Metal buffer creation returned nil");
    auto submit_start = std::chrono::steady_clock::now();
    report[4] = std::chrono::duration<double>(submit_start - wrap_start).count();
    std::string failed = dispatch(m, bx, by, static_cast<uint32_t>(bytes / 8), report[1]);
    report[5] = std::chrono::duration<double>(std::chrono::steady_clock::now() - submit_start).count();
    if (!failed.empty()) return ffi::Error::Internal(failed);
    if (nocopy == 0) std::memcpy(out, by.contents, bytes);
  }
  report[0] = std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count();
  return ffi::Error::Success();
}

XLA_FFI_DEFINE_HANDLER_SYMBOL(MetalNegate, NegateImpl,
                              ffi::Ffi::Bind()
                                  .Arg<ffi::AnyBuffer>()
                                  .Ret<ffi::AnyBuffer>()
                                  .Ret<ffi::Buffer<ffi::F64>>()
                                  .Attr<int64_t>("nocopy"));

// ---- MetalPairs: the row kernel of poc/sparse/mlx_fixed.py's DeviceMatvec on XLA's buffers ----

// Stats, cumulative since the last MetalPairsLoad; MetalPairsStats copies them out.
enum {
  kCalls, kColumns, kHandler, kWrap, kSubmit, kGpu, kCalls1, kGpu1, kCalls2, kGpu2, kCallsWider, kHitsIn,
  kHitsOut, kMissesIn, kMissesOut, kRounded, kCopied, kOutNew, kOutObject, kOutOffset, kOutSize, kOutUnknown,
  kInAddresses, kOutAddresses, kStats
};
struct PairsState {
  id<MTLComputePipelineState> pipelines[2][2] = {{nil, nil}, {nil, nil}};  // [complex][width - 1]
  id<MTLBuffer> op[9] = {nil, nil, nil, nil, nil, nil, nil, nil, nil};
  int32_t n = 0;
  std::string error;
  double stats[kStats] = {};
  std::unordered_set<uintptr_t> in_addresses, out_addresses;
};
static std::mutex pairs_mutex;
static PairsState pairs;

extern "C" const char* MetalPairsError() { return pairs.error.c_str(); }

// Compiles source with B = 1, 2 and COMPLEX = 0, 1. 0 on success; -1 without a device, -2 if compiling fails.
extern "C" int64_t MetalPairsInit(const char* source) {
  MetalState& m = metal();
  std::lock_guard<std::mutex> lock(pairs_mutex);
  if (m.device == nil) {
    pairs.error = m.error;
    return -1;
  }
  @autoreleasepool {
    for (int complex = 0; complex < 2; ++complex) {
      for (int width = 1; width <= 2; ++width) {
        MTLCompileOptions* options = [MTLCompileOptions new];
        options.preprocessorMacros = @{@"B" : @(width), @"COMPLEX" : @(complex)};
        NSError* err = nil;
        id<MTLLibrary> library = [m.device newLibraryWithSource:@(source) options:options error:&err];
        if (library == nil) {
          pairs.error = std::string("newLibraryWithSource: ") + err.localizedDescription.UTF8String;
          return -2;
        }
        id<MTLFunction> fn = [library newFunctionWithName:@"pairs_rows"];
        id<MTLComputePipelineState> pipeline = [m.device newComputePipelineStateWithFunction:fn error:&err];
        if (pipeline == nil) {
          pairs.error = std::string("newComputePipelineState: ") + err.localizedDescription.UTF8String;
          return -2;
        }
        pairs.pipelines[complex][width - 1] = pipeline;
      }
    }
  }
  return 0;
}

// Copies the operator into Metal buffers: arrays = start, degree (n each), src and the six factor limb arrays
// (entries each), all int32. Clears the wrapped-buffer cache, releasing the last solve's pages, and the stats.
extern "C" int64_t MetalPairsLoad(int64_t n, int64_t entries, const int32_t* const* arrays) {
  MetalState& m = metal();
  std::lock_guard<std::mutex> lock(pairs_mutex);
  if (m.device == nil || pairs.pipelines[0][0] == nil) return -1;
  if (n <= 0 || n > INT32_MAX || entries <= 0) return -2;
  for (int k = 0; k < 9; ++k) {
    size_t bytes = 4 * static_cast<size_t>(k < 2 ? n : entries);
    pairs.op[k] = [m.device newBufferWithBytes:arrays[k] length:bytes options:MTLResourceStorageModeShared];
    if (pairs.op[k] == nil) return -3;
  }
  pairs.n = static_cast<int32_t>(n);
  std::fill(pairs.stats, pairs.stats + kStats, 0.0);
  pairs.in_addresses.clear();
  pairs.out_addresses.clear();
  std::lock_guard<std::mutex> cache_lock(cache_mutex);
  cache.clear();
  return 0;
}

extern "C" void MetalPairsStats(double* out) {
  std::lock_guard<std::mutex> lock(pairs_mutex);
  std::copy(pairs.stats, pairs.stats + kStats, out);
}

// p's bytes wrapped in place through the cache, widened to whole pages (all mapped, since p's bytes lie in
// them; the kernel touches only p's), with p's offset in the buffer. nil if Metal refuses the memory.
static id<MTLBuffer> wrap_pages(id<MTLDevice> device, void* p, size_t bytes, size_t& offset, int& outcome) {
  uintptr_t page = static_cast<uintptr_t>(getpagesize());
  uintptr_t begin = reinterpret_cast<uintptr_t>(p) & ~(page - 1);
  uintptr_t end = (reinterpret_cast<uintptr_t>(p) + bytes + page - 1) & ~(page - 1);
  offset = reinterpret_cast<uintptr_t>(p) - begin;
  if (offset != 0 || end - begin != bytes) pairs.stats[kRounded] += 1;
  return wrap_cached(device, reinterpret_cast<void*>(begin), end - begin, outcome);
}

// y = H x for x of shape (..., n), float64 or complex128, in blocks of two columns, one command buffer per call.
// A float64 x runs the real variant: only the factors' real parts, so the real part of the complex product.
static ffi::Error PairsImpl(ffi::AnyBuffer x, ffi::Result<ffi::AnyBuffer> y) {
  auto start = std::chrono::steady_clock::now();
  MetalState& m = metal();
  std::lock_guard<std::mutex> lock(pairs_mutex);
  if (pairs.n == 0) return ffi::Error::Internal("MetalPairs: no operator loaded (MetalPairsLoad)");
  bool complex = x.element_type() == ffi::DataType::C128;
  if (!complex && x.element_type() != ffi::DataType::F64) {
    return ffi::Error::InvalidArgument("MetalPairs: vec must be float64 or complex128");
  }
  if (y->element_type() != x.element_type() || y->size_bytes() != x.size_bytes()) {
    return ffi::Error::InvalidArgument("MetalPairs: the output must match vec");
  }
  size_t n = static_cast<size_t>(pairs.n);
  if (x.element_count() == 0 || x.element_count() % n != 0) {
    return ffi::Error::InvalidArgument("MetalPairs: vec's last axis must be the operator's " + std::to_string(n));
  }
  size_t columns = x.element_count() / n;
  size_t column_bytes = n * (complex ? 16 : 8);
  size_t bytes = x.size_bytes();
  @autoreleasepool {
    auto wrap_start = std::chrono::steady_clock::now();
    size_t ox = 0, oy = 0;
    int hx = 0, hy = 0;
    id<MTLBuffer> bx = wrap_pages(m.device, x.untyped_data(), bytes, ox, hx);
    id<MTLBuffer> by = wrap_pages(m.device, y->untyped_data(), bytes, oy, hy);
    bool copied = bx == nil || by == nil;
    if (copied) {  // Metal refused the memory: through Metal-owned buffers and back, as the MLX path
      bx = [m.device newBufferWithBytes:x.untyped_data() length:bytes options:MTLResourceStorageModeShared];
      by = [m.device newBufferWithLength:bytes options:MTLResourceStorageModeShared];
      ox = oy = 0;
      if (bx == nil || by == nil) return ffi::Error::Internal("MetalPairs: Metal buffer creation returned nil");
    }
    auto submit_start = std::chrono::steady_clock::now();
    id<MTLCommandBuffer> cb = [m.queue commandBuffer];
    id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
    int32_t n32 = pairs.n;
    for (size_t k = 0; k < columns; k += 2) {
      size_t width = std::min<size_t>(2, columns - k);
      [enc setComputePipelineState:pairs.pipelines[complex][width - 1]];
      [enc setBuffer:bx offset:ox + k * column_bytes atIndex:0];
      for (int a = 0; a < 9; ++a) [enc setBuffer:pairs.op[a] offset:0 atIndex:1 + a];
      [enc setBuffer:by offset:oy + k * column_bytes atIndex:10];
      [enc setBytes:&n32 length:sizeof(n32) atIndex:11];
      [enc dispatchThreads:MTLSizeMake(n, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
    }
    [enc endEncoding];
    [cb commit];
    [cb waitUntilCompleted];
    auto done = std::chrono::steady_clock::now();
    if (cb.status != MTLCommandBufferStatusCompleted) {
      return ffi::Error::Internal(std::string("MetalPairs: command buffer failed: ") +
                                  (cb.error ? cb.error.localizedDescription.UTF8String : "no error object"));
    }
    if (copied) std::memcpy(y->untyped_data(), by.contents, bytes);
    double gpu = cb.GPUEndTime - cb.GPUStartTime;
    double* s = pairs.stats;
    s[kCalls] += 1;
    s[kColumns] += static_cast<double>(columns);
    s[kWrap] += std::chrono::duration<double>(submit_start - wrap_start).count();
    s[kSubmit] += std::chrono::duration<double>(done - submit_start).count();
    s[kGpu] += gpu;
    int slot = columns == 1 ? kCalls1 : columns == 2 ? kCalls2 : kCallsWider;
    s[slot] += 1;
    if (slot != kCallsWider) s[slot + 1] += gpu;
    s[kHitsIn] += hx == 1;
    s[kHitsOut] += hy == 1;
    s[kMissesIn] += hx != 1;
    s[kMissesOut] += hy != 1;
    s[kCopied] += copied;
    if (hy != 1) s[kOutNew - hy] += 1;  // outcomes 0, -1, -2, -3, -4 in order
    pairs.in_addresses.insert(reinterpret_cast<uintptr_t>(x.untyped_data()));
    pairs.out_addresses.insert(reinterpret_cast<uintptr_t>(y->untyped_data()));
    s[kInAddresses] = static_cast<double>(pairs.in_addresses.size());
    s[kOutAddresses] = static_cast<double>(pairs.out_addresses.size());
  }
  pairs.stats[kHandler] += std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count();
  return ffi::Error::Success();
}

XLA_FFI_DEFINE_HANDLER_SYMBOL(MetalPairs, PairsImpl, ffi::Ffi::Bind().Arg<ffi::AnyBuffer>().Ret<ffi::AnyBuffer>());
