#include <iostream>
#include <new>
#include <cstdint>

#define LANTERN_BUILD

#include <torch/torch.h>

#include "lantern/lantern.h"
#include "lantern/scalar_argument.h"
#include "utils.hpp"

void *_lantern_Scalar(void *value, const char *type) {
  LANTERN_FUNCTION_START
  torch::Scalar out;
  auto TYPE = std::string(type);

  if (TYPE == "int") {
    out = *reinterpret_cast<int *>(value);
  } else if (TYPE == "bool") {
    out = *reinterpret_cast<bool *>(value);
  } else if (TYPE == "double") {
    out = *reinterpret_cast<double *>(value);
  }

  return make_raw::Scalar(out);
  LANTERN_FUNCTION_END
}

// Only primitive values are constructed in caller-owned storage. Check size
// and alignment at runtime instead of exposing LibTorch's Scalar layout.
extern "C" {
#ifdef _WIN32
__declspec(dllexport)
#endif
bool _lantern_scalar_construct_v1(void* storage, std::size_t size,
    lantern_scalar_argument::Kind kind, std::int64_t integer, double real) {
  if (!storage || size < sizeof(torch::Scalar) ||
      reinterpret_cast<std::uintptr_t>(storage) % alignof(torch::Scalar) != 0) {
    return false;
  }
  switch (kind) {
    case lantern_scalar_argument::Kind::Integer:
      new (storage) torch::Scalar(static_cast<int>(integer));
      return true;
    case lantern_scalar_argument::Kind::Double:
      new (storage) torch::Scalar(real);
      return true;
    case lantern_scalar_argument::Kind::Logical:
      new (storage) torch::Scalar(integer != 0);
      return true;
  }
  return false;
}

#ifdef _WIN32
__declspec(dllexport)
#endif
void _lantern_scalar_destroy_v1(void* storage) {
  static_cast<torch::Scalar*>(storage)->~Scalar();
}
}  // extern "C"

void *_lantern_Scalar_dtype(void *self) {
  LANTERN_FUNCTION_START
  auto v = from_raw::Scalar(self);
  return make_raw::Dtype(v.type());
  LANTERN_FUNCTION_END
}

float _lantern_Scalar_to_float(void *self) {
  LANTERN_FUNCTION_START
  auto v = from_raw::Scalar(self);
  return v.toFloat();
  LANTERN_FUNCTION_END_RET(0.0f)
}

int _lantern_Scalar_to_int(void *self) {
  LANTERN_FUNCTION_START
  auto v = from_raw::Scalar(self);
  return v.toInt();
  LANTERN_FUNCTION_END_RET(0)
}

double _lantern_Scalar_to_double(void *self) {
  LANTERN_FUNCTION_START
  auto v = from_raw::Scalar(self);
  return v.toDouble();
  LANTERN_FUNCTION_END_RET(0)
}

bool _lantern_Scalar_to_bool(void *self) {
  LANTERN_FUNCTION_START
  auto v = from_raw::Scalar(self);
  return v.toBool();
  LANTERN_FUNCTION_END_RET(false)
}

void *_lantern_Scalar_nullopt() {
  LANTERN_FUNCTION_START
  return make_raw::optional::Scalar(c10::nullopt);
  LANTERN_FUNCTION_END
}

void *_lantern_vector_Scalar_new() {
  LANTERN_FUNCTION_START
  return (void *)make_raw::vector::Scalar({});
  LANTERN_FUNCTION_END
}

void _lantern_vector_Scalar_push_back(void *self, void *value) {
  LANTERN_FUNCTION_START
  from_raw::vector::Scalar(self).push_back(from_raw::Scalar(value));
  LANTERN_FUNCTION_END_VOID
}

int64_t _lantern_vector_Scalar_size(void *self) {
  LANTERN_FUNCTION_START
  return from_raw::vector::Scalar(self).size();
  LANTERN_FUNCTION_END
}

void *_lantern_vector_Scalar_at(void *self, int64_t index) {
  LANTERN_FUNCTION_START
  return make_raw::Scalar(from_raw::vector::Scalar(self).at(index));
  LANTERN_FUNCTION_END
}
