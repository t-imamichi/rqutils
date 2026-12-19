// An XLA FFI handler running a Metal kernel on XLA's own CPU buffers, for poc/sparse/metal_ffi.py.
//
// Apple silicon's unified memory makes an XLA CPU buffer and a Metal shared buffer the same physical memory,
// so newBufferWithBytesNoCopy can wrap XLA's input and output in place, with no copy either way. The kernel
// is a stand-in: it negates each float64 by flipping its sign bit, which is exact and checkable bit for bit.
// poc/sparse/mlx-pairs.md, section 18.

#import <Foundation/Foundation.h>
#import <Metal/Metal.h>

#include <mach/mach.h>
#include <mach/mach_vm.h>
#include <sys/mman.h>
#include <unistd.h>

#include <chrono>
#include <cstdint>
#include <cstring>
#include <mutex>
#include <string>
#include <unordered_map>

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

// The VM object backing p and its region's start; false if unknown. Ids are recycled once an object is freed,
// so a match proves the same memory only while something holds the old object (MetalFfiRemapTest).
static bool backing(void* p, uint64_t& object, uint64_t& region) {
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
    region = addr;
    return object != 0;
  }
}

// backing()'s object for p, 0 if unknown: exported so metal_ffi.py can watch ids across remaps.
extern "C" uint64_t MetalFfiObject(void* p) {
  uint64_t object = 0, region = 0;
  return backing(p, object, region) ? object : 0;
}

// Wrapped buffers kept across calls, keyed by address, reused only while the same VM object backs it.
struct Wrapped {
  size_t bytes;
  uint64_t object;
  uint64_t region;
  id<MTLBuffer> buffer;
};
static std::mutex cache_mutex;
static std::unordered_map<uintptr_t, Wrapped> cache;

static id<MTLBuffer> wrap_cached(id<MTLDevice> device, void* p, size_t bytes, bool& hit) {
  uint64_t object = 0, region = 0;
  bool known = backing(p, object, region);
  std::lock_guard<std::mutex> lock(cache_mutex);
  uintptr_t key = reinterpret_cast<uintptr_t>(p);
  auto it = cache.find(key);
  hit = known && it != cache.end() && it->second.bytes == bytes && it->second.object == object &&
        it->second.region == region;
  if (hit) return it->second.buffer;
  if (it != cache.end()) cache.erase(it);
  id<MTLBuffer> buffer = [device newBufferWithBytesNoCopy:p length:bytes options:MTLResourceStorageModeShared
                                              deallocator:nil];
  if (known && buffer != nil) {
    if (cache.size() >= 8) cache.erase(cache.begin());  // each entry pins its pages
    cache[key] = Wrapped{bytes, object, region, buffer};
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
// holding other values over it, and apply it through the cache again. result = [first call's input hit, second
// call's input hit, second output correct, VM objects equal]. Returns 0; -1 without a device, -2 if mmap fails,
// -3 if a dispatch fails.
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
    bool first = false, second = false, hit = false;
    uint64_t before = 0, after = 0, region = 0;
    double gpu = 0.0;
    for (uint32_t k = 0; k < n; ++k) in[k] = 1.0;
    id<MTLBuffer> bx = wrap_cached(m.device, in, bytes, first);
    id<MTLBuffer> by = wrap_cached(m.device, out, bytes, hit);
    backing(in, before, region);
    if (!dispatch(m, bx, by, n, gpu).empty()) status = -3;
    bx = nil;
    if (mmap(in, bytes, prot, flags | MAP_FIXED, -1, 0) == MAP_FAILED) status = -2;
    for (uint32_t k = 0; k < n; ++k) in[k] = 2.0;
    backing(in, after, region);
    bx = wrap_cached(m.device, in, bytes, second);
    by = wrap_cached(m.device, out, bytes, hit);
    if (!dispatch(m, bx, by, n, gpu).empty()) status = -3;
    bool correct = true;
    for (uint32_t k = 0; k < n && correct; ++k) correct = out[k] == -2.0;
    result[0] = first ? 1.0 : 0.0;
    result[1] = second ? 1.0 : 0.0;
    result[2] = correct ? 1.0 : 0.0;
    result[3] = before == after ? 1.0 : 0.0;
  }
  {
    std::lock_guard<std::mutex> lock(cache_mutex);
    cache.erase(reinterpret_cast<uintptr_t>(in));
    cache.erase(reinterpret_cast<uintptr_t>(out));
  }
  munmap(in, bytes);
  munmap(out, bytes);
  return status;
}

// info = [handler s, GPU s, input address mod page, output mod page, wrap s, submit-to-complete s, input
// address, output address, input cache hit, output cache hit, input VM object, output VM object].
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
  uint64_t object = 0, region = 0;
  report[10] = backing(in, object, region) ? static_cast<double>(object) : -1.0;
  report[11] = backing(out, object, region) ? static_cast<double>(object) : -1.0;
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
        bool hx = false, hy = false;
        bx = wrap_cached(m.device, in, bytes, hx);
        by = wrap_cached(m.device, out, bytes, hy);
        report[8] = hx ? 1.0 : 0.0;
        report[9] = hy ? 1.0 : 0.0;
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
