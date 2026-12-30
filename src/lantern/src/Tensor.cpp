#include <iostream>
#include <mutex>
#include <regex>
#include <unordered_map>

#define LANTERN_BUILD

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
struct BlobOwner {
  void *context;
  void (*deleter)(void *);
  // Set once creating the tensor can't fail anymore: until then the caller
  // keeps the ownership.
  bool owned = false;

  ~BlobOwner() {
    if (owned) deleter(context);
  }
};
}  // namespace

void *_lantern_from_blob_owned(void *data, int64_t *sizes, size_t sizes_size,
                               int64_t *strides, size_t strides_size,
                               void *options, void *context,
                               void (*deleter)(void *)) {
  LANTERN_FUNCTION_START
  auto owner = std::make_shared<BlobOwner>(BlobOwner{context, deleter});
  // Destroying the storage destroys this function, and the owner with it.
  auto release = [owner](void *) {};
  auto size = torch::IntArrayRef(sizes, sizes_size);
  auto opts = from_raw::TensorOptions(options);

  auto tensor =
      strides_size == 0
          ? torch::from_blob(data, size, release, opts)
          : torch::from_blob(data, size,
                             torch::IntArrayRef(strides, strides_size),
                             release, opts);
  void *out = make_raw::Tensor(tensor);
  owner->owned = true;
  return out;
  LANTERN_FUNCTION_END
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
