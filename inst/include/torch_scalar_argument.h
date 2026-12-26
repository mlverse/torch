#pragma once

#include <cstddef>
#include <cstdint>
#include <memory>

// Primitive scalar arguments are short-lived and consumed synchronously by
// generated Lantern calls. Keep storage with the call instead of creating a
// shared owner for each numeric value. Existing scalar objects retain their
// normal ownership.
class TorchScalarArgument {
 public:
  explicit TorchScalarArgument(SEXP x);
  ~TorchScalarArgument();

  TorchScalarArgument(const TorchScalarArgument&) = delete;
  TorchScalarArgument& operator=(const TorchScalarArgument&) = delete;

  void* get() const { return ptr_; }

 private:
  void initialize(LanternScalarKind kind, std::int64_t integer,
                  double real);

  // LibTorch scalars can be over-aligned relative to std::max_align_t (for
  // example, 16-byte Scalars on Apple ARM64). Lantern also checks alignment.
  alignas(32) unsigned char storage_[64];
  XPtrTorchScalar owner_{std::shared_ptr<void>{}};
  void* ptr_ = nullptr;
};

namespace Rcpp {
namespace traits {
// Return a prvalue so C++17 guaranteed copy elision keeps the inline
// storage at its final address throughout the call.
template <> class Exporter<TorchScalarArgument> {
 public:
  explicit Exporter(SEXP x) : x_(x) {}
  TorchScalarArgument get() { return TorchScalarArgument(x_); }

 private:
  SEXP x_;
};
}  // namespace traits
}  // namespace Rcpp
