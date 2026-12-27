#include <algorithm>
#include <cstring>
#include <cstddef>
#include <type_traits>
#include <iostream>
#include <mutex>
#include <regex>
#include <unordered_map>

#define LANTERN_BUILD

#include <ATen/TracerMode.h>
#include <torch/torch.h>

#include "lantern/lantern.h"
#include "utils.hpp"

void *_lantern_from_blob(void *data, int64_t *sizes, size_t sizes_size,
                         int64_t *strides, size_t strides_size, void *options) {
  LANTERN_FUNCTION_START
  if (strides_size == 0) {
    auto ten = new torch::Tensor();
    return make_raw::Tensor(torch::from_blob(
      data, 
      std::vector<int64_t>(sizes, sizes + sizes_size),
      from_raw::TensorOptions(options)
    ));
  } else {
    return make_raw::Tensor(torch::from_blob(
      data, 
      std::vector<int64_t>(sizes, sizes + sizes_size),
      std::vector<int64_t>(strides, strides + strides_size),
      from_raw::TensorOptions(options)
    ));
  }
  LANTERN_FUNCTION_END
}

namespace {
// R complex vectors use two doubles per element, in real/imaginary order.
// Copy bytes rather than borrowing R storage, which may have a smaller
// alignment requirement than c10::complex<double>.
using ComplexDouble = c10::complex<double>;
static_assert(std::is_trivially_copyable_v<ComplexDouble>);
static_assert(sizeof(ComplexDouble) == 2 * sizeof(double));
static_assert(offsetof(ComplexDouble, real_) == 0);
static_assert(offsetof(ComplexDouble, imag_) == sizeof(double));

// R stores arrays in column-major order, including arrays with singleton and
// empty dimensions. Use a strided view only for the duration of the copy.
std::vector<int64_t> r_array_strides(at::IntArrayRef sizes) {
  std::vector<int64_t> strides(sizes.size());
  int64_t stride = 1;
  for (size_t i = 0; i < sizes.size(); ++i) {
    strides[i] = stride;
    stride *= sizes[i];
  }
  return strides;
}

at::ScalarType r_storage_dtype(LanternRStorageType storage) {
  switch (storage) {
    case LanternRStorageType::Raw: return torch::kUInt8;
    case LanternRStorageType::Integer:
    case LanternRStorageType::Logical: return torch::kInt32;
    case LanternRStorageType::Double: return torch::kFloat64;
    case LanternRStorageType::Integer64: return torch::kInt64;
    case LanternRStorageType::Complex: return torch::kComplexDouble;
  }
  TORCH_CHECK(false, "Unsupported R storage type");
}

at::ScalarType r_default_dtype(LanternRStorageType storage) {
  switch (storage) {
    case LanternRStorageType::Integer: return torch::kInt64;
    case LanternRStorageType::Logical: return torch::kBool;
    case LanternRStorageType::Double: return torch::kFloat32;
    case LanternRStorageType::Complex: return torch::kComplexFloat;
    default: return r_storage_dtype(storage);
  }
}

LanternRStorageType tensor_r_storage_type(const torch::Tensor& tensor) {
  if (tensor.is_complex()) return LanternRStorageType::Complex;
  switch (tensor.scalar_type()) {
    case torch::kUInt8: return LanternRStorageType::Raw;
    case torch::kInt32: return LanternRStorageType::Integer;
    case torch::kBool: return LanternRStorageType::Logical;
    case torch::kFloat64:
    case torch::kFloat32:
    case torch::kFloat16: return LanternRStorageType::Double;
    case torch::kInt64: return LanternRStorageType::Integer64;
    default: TORCH_CHECK(false, "dtype '", c10::toString(tensor.scalar_type()), "' not handled");
  }
}
}  // namespace

void* _lantern_Tensor_from_r_array(void* data, const int64_t* sizes,
    size_t ndim, LanternRStorageType storage, void* dtype, void* device,
    bool requires_grad, bool pin_memory) {
  LANTERN_FUNCTION_START
  auto shape = at::IntArrayRef(sizes, ndim);
  auto strides = r_array_strides(shape);
  auto source_options = torch::TensorOptions().dtype(r_storage_dtype(storage)).device(torch::kCPU);
  auto source = [&]() {
    if (storage == LanternRStorageType::Complex) {
      // Capture the initialized buffer as a constant. The tracer cannot see memcpy.
      at::tracer::impl::NoTracerDispatchMode guard;
      auto buffer = torch::empty_strided(shape, strides, source_options);
      if (buffer.numel() > 0) {
        std::memcpy(buffer.data_ptr(), data, buffer.numel() * sizeof(ComplexDouble));
      }
      return buffer;
    }
    return torch::from_blob(data, shape, strides, source_options);
  }();
  auto options = torch::TensorOptions().dtype(
      dtype ? from_raw::Dtype(dtype) : r_default_dtype(storage))
      .pinned_memory(pin_memory);
  if (device) options = options.device(from_raw::Device(device));

  // PyTorch's contiguous transpose and integer conversion kernels are faster
  // in separate passes for strided int32 input on CPU.
  if (!source.is_contiguous() && source.scalar_type() == torch::kInt32 &&
      options.dtype() != source.dtype() && options.device().is_cpu()) {
    auto result = source.contiguous().to(options);
    return make_raw::Tensor(result.set_requires_grad(requires_grad));
  }

  // One synchronous copy combines dtype conversion and layout conversion.
  // Force a copy even if the source is already contiguous and has the same
  // dtype, because the R buffer may be modified or collected after returning.
  bool copy = storage != LanternRStorageType::Complex || !source.is_contiguous();
  auto result = source.to(options, false, copy, torch::MemoryFormat::Contiguous);
  return make_raw::Tensor(result.set_requires_grad(requires_grad));
  LANTERN_FUNCTION_END
}

LanternRStorageType _lantern_Tensor_r_storage_type(void* self) {
  LANTERN_FUNCTION_START
  return tensor_r_storage_type(from_raw::Tensor(self));
  LANTERN_FUNCTION_END_RET(LanternRStorageType::Double)
}

void _lantern_Tensor_copy_to_r_array(void* self, void* data) {
  LANTERN_FUNCTION_START
  auto& source = from_raw::Tensor(self);
  if (source.numel() == 0) return;
  auto storage = tensor_r_storage_type(source);
  auto strides = r_array_strides(source.sizes());
  auto size = source.numel();
  bool column_contiguous = source.device().is_cpu() && !source.is_neg() && !source.is_conj();
  for (int64_t i = 0; column_contiguous && i < source.dim(); ++i) {
    if (source.size(i) > 1 && source.stride(i) != strides[i]) column_contiguous = false;
  }
  if (column_contiguous) {
    if (r_storage_dtype(storage) == source.scalar_type()) {
      std::memcpy(data, source.const_data_ptr(), size * source.element_size());
      return;
    }
    if (source.scalar_type() == torch::kFloat32) {
      auto* input = source.const_data_ptr<float>();
      std::transform(input, input + size, static_cast<double*>(data),
                     [](float value) { return static_cast<double>(value); });
      return;
    }
  }
  auto options = torch::TensorOptions().dtype(r_storage_dtype(storage)).device(torch::kCPU);
  torch::NoGradGuard guard;
  if (storage == LanternRStorageType::Complex) {
    auto buffer = torch::empty_strided(source.sizes(), strides, options);
    buffer.copy_(source, false);
    std::memcpy(data, buffer.const_data_ptr(), size * sizeof(ComplexDouble));
    return;
  }
  auto destination = torch::from_blob(data, source.sizes(), strides, options);
  destination.copy_(source, false);
  LANTERN_FUNCTION_END_VOID
}

void _lantern_buffer_from_tensor (void* tensor, void* buffer, int n) {
  LANTERN_FUNCTION_START
  auto t = from_raw::Tensor(tensor);
  auto data_ptr = t.storage().data_ptr().get();
  memcpy(buffer, data_ptr, n);
  LANTERN_FUNCTION_END_VOID
}

const char *_lantern_Tensor_StreamInsertion(void *x) {
  LANTERN_FUNCTION_START
  std::stringstream ss;

  auto tensor = from_raw::Tensor(x);

  // the stream insertion method for quantized tensors does not
  // exist so we dequantize before printing.
  if (tensor.is_quantized()) {
    tensor = tensor.dequantize();
  }

  // the stream insertion method calls is_contiguous() which is not
  // supported for compressed sparse tensors (CSR, CSC, BSR, BSC).
  // Convert to dense before printing.
  if (tensor.is_sparse_csr()) {
    tensor = tensor.to_dense();
  }

  // the stream insertion method seems to cast tensors to float64
  // before printing and that's not supported by the MPS device
  // thus we first cast to CPU, print and later do a regex replace
  // to change the device to MPS.
  auto is_mps = (tensor.dtype() != torch::ScalarType::Undefined);
  if (is_mps) {
    is_mps = (tensor.device().is_mps());
  }
  if (is_mps) {
    tensor = tensor.cpu();
  }

  ss << tensor;
  std::string str = ss.str();
  
  if (is_mps) {
    str = std::regex_replace(str, std::regex("CPU"), "MPS");
  }
  
  char *cstr = new char[str.length() + 1];
  strcpy(cstr, str.c_str());
  return cstr;
  LANTERN_FUNCTION_END
}

void *_lantern_Tensor_clone(void *self) {
  LANTERN_FUNCTION_START
  torch::Tensor x = from_raw::Tensor(self);
  return make_raw::Tensor(x.clone());
  LANTERN_FUNCTION_END
}

void *_lantern_Tensor_permute(void *self, void *dims) {
  LANTERN_FUNCTION_START
  torch::Tensor x = from_raw::Tensor(self);
  auto y = from_raw::vector::int64_t(dims);
  return make_raw::Tensor(x.permute(y));
  LANTERN_FUNCTION_END
}

void *_lantern_Tensor_contiguous(void *self) {
  LANTERN_FUNCTION_START
  torch::Tensor x = from_raw::Tensor(self);
  return make_raw::Tensor(x.contiguous());
  LANTERN_FUNCTION_END
}

void *_lantern_Tensor_to(void *self, void *options) {
  LANTERN_FUNCTION_START
  torch::Tensor x = from_raw::Tensor(self);
  auto y = from_raw::TensorOptions(options);
  return make_raw::Tensor(x.to(y));
  LANTERN_FUNCTION_END
}

void *_lantern_Tensor_set_requires_grad(void *self, bool requires_grad) {
  LANTERN_FUNCTION_START
  torch::Tensor x = from_raw::Tensor(self);
  return make_raw::Tensor(x.set_requires_grad(requires_grad));
  LANTERN_FUNCTION_END
}

double *_lantern_Tensor_data_ptr_double(void *self) {
  LANTERN_FUNCTION_START
  torch::Tensor x = from_raw::Tensor(self);
  return x.data_ptr<double>();
  LANTERN_FUNCTION_END
}

uint8_t *_lantern_Tensor_data_ptr_uint8_t(void *self) {
  LANTERN_FUNCTION_START
  torch::Tensor x = from_raw::Tensor(self);
  return x.data_ptr<uint8_t>();
  LANTERN_FUNCTION_END
}

int64_t *_lantern_Tensor_data_ptr_int64_t(void *self) {
  LANTERN_FUNCTION_START
  torch::Tensor x = from_raw::Tensor(self);
  return x.data_ptr<int64_t>();
  LANTERN_FUNCTION_END
}

int32_t *_lantern_Tensor_data_ptr_int32_t(void *self) {
  LANTERN_FUNCTION_START
  torch::Tensor x = from_raw::Tensor(self);
  return x.data_ptr<int32_t>();
  LANTERN_FUNCTION_END
}

int16_t *_lantern_Tensor_data_ptr_int16_t(void *self) {
  LANTERN_FUNCTION_START
  torch::Tensor x = from_raw::Tensor(self);
  return x.data_ptr<int16_t>();
  LANTERN_FUNCTION_END
}

bool *_lantern_Tensor_data_ptr_bool(void *self) {
  LANTERN_FUNCTION_START
  torch::Tensor x = from_raw::Tensor(self);
  return x.data_ptr<bool>();
  LANTERN_FUNCTION_END
}

int64_t _lantern_Tensor_numel(void *self) {
  LANTERN_FUNCTION_START
  torch::Tensor x = from_raw::Tensor(self);
  return x.numel();
  LANTERN_FUNCTION_END_RET(0)
}

int64_t _lantern_Tensor_element_size(void *self) {
  LANTERN_FUNCTION_START
  torch::Tensor x = from_raw::Tensor(self);
  return x.element_size();
  LANTERN_FUNCTION_END_RET(0)
}

int64_t _lantern_Tensor_ndimension(void *self) {
  LANTERN_FUNCTION_START
  torch::Tensor x = from_raw::Tensor(self);
  return x.ndimension();
  LANTERN_FUNCTION_END_RET(0)
}

int64_t _lantern_Tensor_size(void *self, int64_t i) {
  LANTERN_FUNCTION_START
  torch::Tensor x = from_raw::Tensor(self);
  return x.size(i);
  LANTERN_FUNCTION_END_RET(0)
}

void *_lantern_Tensor_dtype(void *self) {
  LANTERN_FUNCTION_START
  torch::Tensor x = from_raw::Tensor(self);
  torch::Dtype dtype = c10::typeMetaToScalarType(x.dtype());
  return make_raw::Dtype(dtype);
  LANTERN_FUNCTION_END
}

void *_lantern_Tensor_device(void *self) {
  LANTERN_FUNCTION_START
  torch::Tensor x = from_raw::Tensor(self);
  torch::Device device = x.device();
  return make_raw::Device(device);
  LANTERN_FUNCTION_END
}

bool _lantern_Tensor_is_undefined(void *self) {
  LANTERN_FUNCTION_START
  torch::Tensor x = from_raw::Tensor(self);
  ;
  return x.dtype() == torch::ScalarType::Undefined;
  LANTERN_FUNCTION_END_RET(false)
}

bool _lantern_Tensor_is_contiguous(void *self) {
  LANTERN_FUNCTION_START
  torch::Tensor x = from_raw::Tensor(self);
  ;
  return x.is_contiguous();
  LANTERN_FUNCTION_END_RET(false)
}

// an utility function to quickly check if a tensor has any zeros
bool _lantern_Tensor_has_any_zeros(void *self) {
  LANTERN_FUNCTION_START
  torch::Tensor x = from_raw::Tensor(self);
  return (x == 0).any().item().toBool();
  LANTERN_FUNCTION_END
}

void *_lantern_normal_double_double_intarrayref_generator_tensoroptions(
    double mean, double std, void *size, void *generator, void *options) {
  LANTERN_FUNCTION_START
  auto size_ = from_raw::IntArrayRef(size);
  auto generator_ = from_raw::optional::Generator(generator);
  auto options_ = from_raw::TensorOptions(options);
  auto ten = at::normal(mean, std, size_, generator_, options_);
  return make_raw::Tensor(ten);
  LANTERN_FUNCTION_END
}

void *_lantern_normal_tensor_tensor_generator(void *mean, void *std,
                                              void *generator) {
  LANTERN_FUNCTION_START
  auto mean_ = from_raw::Tensor(mean);
  auto std_ = from_raw::Tensor(std);
  auto generator_ = from_raw::optional::Generator(generator);
  auto ten = at::normal(mean_, std_, generator_);
  return make_raw::Tensor(ten);
  LANTERN_FUNCTION_END
}

void *_lantern_normal_double_tensor_generator(double mean, void *std,
                                              void *generator) {
  LANTERN_FUNCTION_START
  auto std_ = from_raw::Tensor(std);
  auto generator_ = from_raw::optional::Generator(generator);
  auto ten = at::normal(mean, std_, generator_);
  return make_raw::Tensor(ten);
  LANTERN_FUNCTION_END
}

void *_lantern_normal_tensor_double_generator(void *mean, double std,
                                              void *generator) {
  LANTERN_FUNCTION_START
  auto mean_ = from_raw::Tensor(mean);
  auto generator_ = from_raw::optional::Generator(generator);
  auto ten = at::normal(mean_, std, generator_);
  return make_raw::Tensor(ten);
  LANTERN_FUNCTION_END
}

namespace {
// Cache R wrapper identity without borrowing TensorImpl's PyObjectSlot. LibTorch
// uses any non-null Python slot in autograd's gradient ownership checks, even
// when the intrusive pointer's Python ownership flag is unset.
//
// Both pointers are non-owning. Each cached R wrapper holds a strong Tensor
// reference, and its finalizer (or explicit release) erases this entry before
// releasing that reference. Thus an entry cannot outlive its TensorImpl.
std::mutex r_tensor_objects_mutex;
std::unordered_map<const c10::TensorImpl *, void *> r_tensor_objects;
}  // namespace

// Keep the historical C API names for the R wrapper identity cache.
void _lantern_tensor_set_pyobj(void *x, void *ptr) {
  LANTERN_FUNCTION_START
  auto t = from_raw::Tensor(x);
  const std::lock_guard<std::mutex> lock(r_tensor_objects_mutex);
  if (ptr) {
    r_tensor_objects[t.unsafeGetTensorImpl()] = ptr;
  } else {
    r_tensor_objects.erase(t.unsafeGetTensorImpl());
  }
  LANTERN_FUNCTION_END_VOID
}

void *_lantern_tensor_get_pyobj(void *x) {
  LANTERN_FUNCTION_START
  auto t = from_raw::Tensor(x);
  const std::lock_guard<std::mutex> lock(r_tensor_objects_mutex);
  auto found = r_tensor_objects.find(t.unsafeGetTensorImpl());
  return found == r_tensor_objects.end() ? nullptr : found->second;
  LANTERN_FUNCTION_END
}

bool _lantern_Tensor_is_sparse (void* x) {
  LANTERN_FUNCTION_START
  auto t = from_raw::Tensor(x);
  return t.is_sparse();
  LANTERN_FUNCTION_END_RET(false)
}

bool _lantern_Tensor_is_sparse_csr (void* x) {
  LANTERN_FUNCTION_START
  auto t = from_raw::Tensor(x);
  return t.is_sparse_csr();
  LANTERN_FUNCTION_END_RET(false)
}
