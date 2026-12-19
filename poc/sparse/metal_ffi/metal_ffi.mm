// An XLA FFI handler running a Metal kernel on XLA's own CPU buffers, for poc/sparse/metal_ffi.py.
//
// Apple silicon's unified memory makes an XLA CPU buffer and a Metal shared buffer the same physical memory,
// so newBufferWithBytesNoCopy can wrap XLA's input and output in place, with no copy either way. The kernel
// is a stand-in: it negates each float64 by flipping its sign bit, which is exact and checkable bit for bit.
// poc/sparse/mlx-pairs.md, section 18.

#import <Foundation/Foundation.h>
#import <Metal/Metal.h>

#include <unistd.h>

#include <chrono>
#include <cstdint>
#include <cstring>
#include <mutex>
#include <string>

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

// info = [handler s, GPU s, input address mod page, output mod page, wrap s, submit-to-complete s, input
// address, output address]; addresses below 2^53 are exact in a double.
// nocopy: 1 wraps XLA's buffers in place, 0 copies through Metal buffers, 2 (probe) copies on the CPU, no GPU.
static ffi::Error NegateImpl(ffi::AnyBuffer x, ffi::Result<ffi::AnyBuffer> y,
                             ffi::Result<ffi::Buffer<ffi::F64>> info, int64_t nocopy) {
  auto start = std::chrono::steady_clock::now();
  size_t bytes = x.size_bytes();
  if (bytes != y->size_bytes() || bytes % 8 != 0 || bytes / 8 > UINT32_MAX) {
    return ffi::Error::InvalidArgument("input and output must be the same whole number of float64s");
  }
  if (info->element_count() != 8) return ffi::Error::InvalidArgument("info must hold 8 float64s");
  double* report = info->typed_data();
  size_t page = static_cast<size_t>(getpagesize());
  void* in = x.untyped_data();
  void* out = y->untyped_data();
  report[2] = static_cast<double>(reinterpret_cast<uintptr_t>(in) % page);
  report[3] = static_cast<double>(reinterpret_cast<uintptr_t>(out) % page);
  report[6] = static_cast<double>(reinterpret_cast<uintptr_t>(in));
  report[7] = static_cast<double>(reinterpret_cast<uintptr_t>(out));
  report[4] = report[5] = 0.0;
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
      bx = [m.device newBufferWithBytesNoCopy:in length:bytes options:MTLResourceStorageModeShared deallocator:nil];
      by = [m.device newBufferWithBytesNoCopy:out length:bytes options:MTLResourceStorageModeShared deallocator:nil];
    } else {
      bx = [m.device newBufferWithBytes:in length:bytes options:MTLResourceStorageModeShared];
      by = [m.device newBufferWithLength:bytes options:MTLResourceStorageModeShared];
    }
    if (bx == nil || by == nil) return ffi::Error::Internal("Metal buffer creation returned nil");
    auto submit_start = std::chrono::steady_clock::now();
    report[4] = std::chrono::duration<double>(submit_start - wrap_start).count();
    uint32_t n = static_cast<uint32_t>(bytes / 8);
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
    report[5] = std::chrono::duration<double>(std::chrono::steady_clock::now() - submit_start).count();
    if (cb.status != MTLCommandBufferStatusCompleted) {
      return ffi::Error::Internal(std::string("command buffer failed: ") +
                                  (cb.error ? cb.error.localizedDescription.UTF8String : "no error object"));
    }
    report[1] = cb.GPUEndTime - cb.GPUStartTime;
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
