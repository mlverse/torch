
#include <torch.h>
#include <optional>
#include <cstddef>

// [[Rcpp::export]]
void cpp_torch_tensor_print(torch::Tensor x, int n) {
  const char* s = lantern_Tensor_StreamInsertion(x.get());
  auto s_string = std::string(s);
  lantern_const_char_delete(
      s);  // above statement has deep copied the s string.

  // https://stackoverflow.com/a/55742744/3297472
  // split string into lines without using streams as they are
  // not supported in older gcc versions
  std::vector<std::string> cont;
  size_t start = 0;
  size_t end;
  while (1) {
    std::string token;
    if ((end = s_string.find("\n", start)) == std::string::npos) {
      if (!(token = s_string.substr(start)).empty()) {
        cont.push_back(token);
      }

      break;
    }

    token = s_string.substr(start, end - start);
    cont.push_back(token);
    start = end + 1;
  }

  bool truncated = false;
  if (static_cast<int>(cont.size()) > n && n > 1) {
    cont.erase(cont.begin() + n, cont.end() - 1);
    truncated = true;
  }

  std::string result;
  for (size_t i = 0; i < cont.size(); i++) {
    result += cont.at(i);

    if (i != cont.size() - 1) result += "\n";

    if (i == cont.size() - 2 && truncated)
      result += "... [the output was truncated (use n=-1 to disable)]\n";
  }

  Rcpp::Rcout << result;
};

void* r_dataptr(SEXP x)
{
  void* p;
  switch(TYPEOF(x))
  {
    case CHARSXP:   p = (void*) CHAR(x); break;
    case LGLSXP:    p = (void*) LOGICAL(x); break;
    case INTSXP:    p = (void*) INTEGER(x); break;
    case REALSXP:   p = (void*) REAL(x); break;
    case CPLXSXP:   p = (void*) COMPLEX(x); break;
    case RAWSXP:    p = (void*) RAW(x); break;
    case EXTPTRSXP: return (char*) R_ExternalPtrAddr(x); break;
    default: Rcpp::stop("invalid object type"); break;
  }
  if (p == NULL) Rcpp::stop("NULL address pointer");
  return p;
}

// Read-only variant that avoids triggering copy-on-write materialization
// on ALTREP objects (e.g. mori shared memory vectors). Use this when
// the caller only needs to read from the buffer (e.g. torch::from_blob).
void* r_dataptr_ro(SEXP x)
{
  void* p;
  switch(TYPEOF(x))
  {
    case CHARSXP:   p = (void*) CHAR(x); break;
    case LGLSXP:
    case INTSXP:
    case REALSXP:
    case CPLXSXP:
    case RAWSXP:    p = (void*) DATAPTR_RO(x); break;
    case EXTPTRSXP: return (char*) R_ExternalPtrAddr(x); break;
    default: Rcpp::stop("invalid object type"); break;
  }
  if (p == NULL) Rcpp::stop("NULL address pointer");
  return p;
}

// [[Rcpp::export]]
torch::Tensor cpp_tensor_from_buffer(const SEXP& data, std::vector<int64_t> shape, XPtrTorchTensorOptions options) {
  return lantern_from_blob(
    r_dataptr_ro(data),
    &shape[0],
    shape.size(),
    // we use the default strides
    nullptr,
    0,
    options.get()
  );
}

// [[Rcpp::export]]
SEXP cpp_buffer_from_tensor (torch::Tensor data) {
  auto n = lantern_Tensor_numel(data.get()) * lantern_Tensor_element_size(data.get());
  SEXP buffer = PROTECT(Rf_allocVector(RAWSXP, n = n));
  lantern_buffer_from_tensor(data.get(), r_dataptr(buffer), n);
  UNPROTECT(1);
  return buffer;
}

#ifndef _WIN32
#include <sys/mman.h>
#include <fcntl.h>
#include <unistd.h>

static int shm_counter = 0;

#endif // _WIN32

// [[Rcpp::export]]
Rcpp::List cpp_tensor_to_shm(torch::Tensor tensor) {
#ifdef _WIN32
  Rcpp::stop("SHM transport is not supported on Windows");
  return Rcpp::List();
#else
  auto numel = lantern_Tensor_numel(tensor.get());
  auto elem_size = lantern_Tensor_element_size(tensor.get());
  size_t nbytes = static_cast<size_t>(numel) * static_cast<size_t>(elem_size);

  // mmap(... , 0, ...) is invalid on POSIX — skip SHM for empty tensors
  if (nbytes == 0) {
    return Rcpp::List::create(
      Rcpp::Named("name") = "",
      Rcpp::Named("nbytes") = 0.0
    );
  }

  std::string name = "/torch_" + std::to_string(getpid()) + "_" +
                     std::to_string(shm_counter++);

  int fd = shm_open(name.c_str(), O_CREAT | O_RDWR, 0600);
  if (fd < 0) Rcpp::stop("shm_open failed: %s", strerror(errno));

  if (ftruncate(fd, nbytes) < 0) {
    close(fd);
    shm_unlink(name.c_str());
    Rcpp::stop("ftruncate failed: %s", strerror(errno));
  }

  void* ptr = mmap(NULL, nbytes, PROT_READ | PROT_WRITE, MAP_SHARED, fd, 0);
  close(fd);
  if (ptr == MAP_FAILED) {
    shm_unlink(name.c_str());
    Rcpp::stop("mmap failed: %s", strerror(errno));
  }

  // Single memcpy: tensor data -> SHM
  lantern_buffer_from_tensor(tensor.get(), ptr, nbytes);
  munmap(ptr, nbytes);

  return Rcpp::List::create(
    Rcpp::Named("name") = name,
    Rcpp::Named("nbytes") = static_cast<double>(nbytes)
  );
#endif
}

// Map SHM, create tensor via from_blob, clone it, then munmap + unlink.
// The clone gives the tensor its own storage so no SHM lifetime concerns:
// derived tensors ($view, $transpose, etc.) share the cloned storage,
// not the SHM mapping.
// [[Rcpp::export]]
torch::Tensor cpp_tensor_from_shm(std::string name, double nbytes_dbl,
                                   std::vector<int64_t> shape,
                                   XPtrTorchTensorOptions options) {
#ifdef _WIN32
  Rcpp::stop("SHM transport is not supported on Windows");
  return torch::Tensor();
#else
  size_t nbytes = static_cast<size_t>(nbytes_dbl);

  int fd = shm_open(name.c_str(), O_RDONLY, 0);
  if (fd < 0) Rcpp::stop("shm_open failed: %s", strerror(errno));

  void* ptr = mmap(NULL, nbytes, PROT_READ, MAP_SHARED, fd, 0);
  close(fd);
  shm_unlink(name.c_str());

  if (ptr == MAP_FAILED) Rcpp::stop("mmap failed: %s", strerror(errno));

  // from_blob aliases the mapping, clone copies into tensor-owned storage
  int64_t* shape_ptr = shape.empty() ? nullptr : &shape[0];
  torch::Tensor view = lantern_from_blob(ptr, shape_ptr, shape.size(), nullptr, 0, options.get());
  torch::Tensor owned = lantern_Tensor_clone(view.get());

  munmap(ptr, nbytes);
  return owned;
#endif
}

// [[Rcpp::export]]
bool cpp_shm_exists(std::string name) {
#ifdef _WIN32
  return false;
#else
  int fd = shm_open(name.c_str(), O_RDONLY, 0);
  if (fd >= 0) {
    close(fd);
    return true;
  }
  return false;
#endif
}

// [[Rcpp::export]]
void cpp_shm_unlink(std::string name) {
#ifdef _WIN32
  Rcpp::stop("SHM transport is not supported on Windows");
#else
  shm_unlink(name.c_str());
#endif
}

// [[Rcpp::export(rng = false)]]
Rcpp::XPtr<XPtrTorchDtype> cpp_torch_tensor_dtype(torch::Tensor x) {
  XPtrTorchDtype out = lantern_Tensor_dtype(x.get());
  return make_xptr<XPtrTorchDtype>(out);
}

torch::Tensor create_tensor_from_tensor(SEXP x) {
  torch::Tensor tensor = lantern_Tensor_clone(Rcpp::as<torch::Tensor>(x).get());
  return lantern_detach_tensor(tensor.get());
}

// [[Rcpp::export]]
torch::Tensor torch_tensor_cpp(SEXP x, Rcpp::Nullable<torch::Dtype> dtype,
                               Rcpp::Nullable<torch::Device> device,
                               bool requires_grad, bool pin_memory) {
  std::optional<torch::Dtype> requested_dtype;
  if (dtype.isNotNull()) requested_dtype.emplace(Rcpp::as<torch::Dtype>(dtype));
  std::optional<torch::Device> requested_device;
  if (device.isNotNull()) requested_device.emplace(Rcpp::as<torch::Device>(device));

  if (TYPEOF(x) == EXTPTRSXP) {
    if (!Rf_inherits(x, "torch_tensor")) Rcpp::stop("R type not handled");
    auto tensor = create_tensor_from_tensor(x);
    auto final_type = requested_dtype ? *requested_dtype
        : torch::Dtype(lantern_Tensor_dtype(tensor.get()));
    torch::TensorOptions options = lantern_TensorOptions();
    options = lantern_TensorOptions_dtype(options.get(), final_type.get());
    if (requested_device) options = lantern_TensorOptions_device(options.get(), requested_device->get());
    options = lantern_TensorOptions_pinned_memory(options.get(), pin_memory);
    tensor = lantern_Tensor_to(tensor.get(), options.get());
    return lantern_Tensor_set_requires_grad(tensor.get(), requires_grad);
  }

  static_assert(sizeof(Rcomplex) == 2 * sizeof(double));
  static_assert(offsetof(Rcomplex, r) == 0);
  static_assert(offsetof(Rcomplex, i) == sizeof(double));

  LanternRStorageType storage;
  switch (TYPEOF(x)) {
    case INTSXP: storage = LanternRStorageType::Integer; break;
    case REALSXP: storage = Rf_inherits(x, "integer64") ? LanternRStorageType::Integer64 : LanternRStorageType::Double; break;
    case LGLSXP:
    case NILSXP: storage = LanternRStorageType::Logical; break;
    case RAWSXP: storage = LanternRStorageType::Raw; break;
    case CPLXSXP: storage = LanternRStorageType::Complex; break;
    default: Rcpp::stop("R type not handled");
  }
  SEXP dim = Rf_getAttrib(x, R_DimSymbol);
  auto sizes = Rf_isNull(dim)
      ? std::vector<int64_t>{Rf_isNull(x) ? 0 : XLENGTH(x)}
      : Rcpp::as<std::vector<int64_t>>(dim);
  void* data = Rf_isNull(x) ? nullptr : r_dataptr_ro(x);
  return lantern_Tensor_from_r_array(data, sizes.data(), sizes.size(), storage,
      requested_dtype ? requested_dtype->get() : nullptr,
      requested_device ? requested_device->get() : nullptr,
      requires_grad, pin_memory);
}

Rcpp::IntegerVector tensor_dimensions(torch::Tensor x) {
  int64_t ndim = lantern_Tensor_ndimension(x.get());
  Rcpp::IntegerVector dimensions(ndim);
  for (int i = 0; i < ndim; ++i) {
    dimensions[i] = lantern_Tensor_size(x.get(), i);
  }
  return dimensions;
}

// [[Rcpp::export]]
SEXP cpp_as_array(Rcpp::XPtr<torch::Tensor> x) {
  auto storage = lantern_Tensor_r_storage_type(x->get());
  SEXPTYPE type;
  switch (storage) {
    case LanternRStorageType::Raw: type = RAWSXP; break;
    case LanternRStorageType::Integer: type = INTSXP; break;
    case LanternRStorageType::Logical: type = LGLSXP; break;
    case LanternRStorageType::Complex: type = CPLXSXP; break;
    case LanternRStorageType::Double:
    case LanternRStorageType::Integer64: type = REALSXP; break;
    default: Rcpp::stop("Unsupported R storage type");
  }
  auto length = lantern_Tensor_numel(x->get());
  Rcpp::Shield<SEXP> out(Rf_allocVector(type, length));
  if (length > 0) lantern_Tensor_copy_to_r_array(x->get(), r_dataptr(out));

  auto dims = tensor_dimensions(*x.get());
  if (dims.size() > 1 || storage == LanternRStorageType::Complex) {
    Rf_setAttrib(out, R_DimSymbol, dims);
  }
  if (storage == LanternRStorageType::Integer64) {
    if (dims.size() == 2) {
      Rf_setAttrib(out, R_ClassSymbol, Rcpp::CharacterVector::create("matrix", "array", "integer64"));
    } else if (dims.size() > 2) {
      Rf_setAttrib(out, R_ClassSymbol, Rcpp::CharacterVector::create("array", "integer64"));
    } else {
      Rf_setAttrib(out, R_ClassSymbol, Rcpp::CharacterVector::create("integer64"));
    }
  }
  return out;
}

// [[Rcpp::export(rng = false)]]
int cpp_tensor_element_size(Rcpp::XPtr<torch::Tensor> x) {
  return lantern_Tensor_element_size(x->get());
}

// [[Rcpp::export(rng = false)]]
std::vector<int> cpp_tensor_dim(Rcpp::XPtr<torch::Tensor> x) {
  auto ndim = lantern_Tensor_ndimension(x->get());
  std::vector<int> out;
  for (int i = 0; i < ndim; i++) {
    out.push_back(lantern_Tensor_size(x->get(), i));
  }
  return out;
}

// [[Rcpp::export(rng = false)]]
int cpp_tensor_ndim (torch::Tensor x) {
  return lantern_Tensor_ndimension(x.get());
}

// [[Rcpp::export(rng = false)]]
int cpp_tensor_numel(Rcpp::XPtr<torch::Tensor> x) {
  return lantern_Tensor_numel(x->get());
}

// [[Rcpp::export(rng = false)]]
Rcpp::XPtr<XPtrTorchDevice> cpp_tensor_device(Rcpp::XPtr<torch::Tensor> self) {
  XPtrTorchDevice out = lantern_Tensor_device(self->get());
  return make_xptr<XPtrTorchDevice>(out);
}

// [[Rcpp::export(rng = false)]]
bool cpp_tensor_is_undefined(Rcpp::XPtr<torch::Tensor> self) {
  return lantern_Tensor_is_undefined(self->get());
}

// [[Rcpp::export]]
bool cpp_tensor_is_contiguous(Rcpp::XPtr<torch::Tensor> self) {
  return lantern_Tensor_is_contiguous(self->get());
}

// [[Rcpp::export]]
void cpp_set_num_threads(int n) { lantern_set_num_threads(n); }

// [[Rcpp::export]]
void cpp_set_num_interop_threads(int n) { lantern_set_num_interop_threads(n); }

// [[Rcpp::export]]
int cpp_get_num_threads() { return lantern_get_num_threads(); }

// [[Rcpp::export]]
int cpp_get_num_interop_threads() { return lantern_get_num_interop_threads(); }

// [[Rcpp::export]]
torch::Tensor cpp_namespace_normal_double_double(
    double mean, double std, std::vector<int64_t> size,
    XPtrTorchOptionalGenerator generator, torch::TensorOptions options) {
  torch::Tensor out =
      lantern_normal_double_double_intarrayref_generator_tensoroptions(
          mean, std,
          XPtrTorchvector_int64_t(
              lantern_vector_int64_t(size.data(), size.size()))
              .get(),
          generator.get(), options.get());
  return out;
}

// [[Rcpp::export]]
torch::Tensor cpp_namespace_normal_double_tensor(
    double mean, Rcpp::XPtr<torch::Tensor> std,
    XPtrTorchOptionalGenerator generator) {
  torch::Tensor out = lantern_normal_double_tensor_generator(mean, std->get(),
                                                             generator.get());
  return out;
}

// [[Rcpp::export]]
torch::Tensor cpp_namespace_normal_tensor_double(
    Rcpp::XPtr<torch::Tensor> mean, double std,
    XPtrTorchOptionalGenerator generator) {
  torch::Tensor out = lantern_normal_tensor_double_generator(mean->get(), std,
                                                             generator.get());
  return out;
}

// [[Rcpp::export]]
torch::Tensor cpp_namespace_normal_tensor_tensor(
    Rcpp::XPtr<torch::Tensor> mean, Rcpp::XPtr<torch::Tensor> std,
    XPtrTorchOptionalGenerator generator) {
  torch::Tensor out = lantern_normal_tensor_tensor_generator(
      mean->get(), std->get(), generator.get());
  return out;
}

// [[Rcpp::export]]
torch::Tensor nnf_pad_circular(torch::Tensor input,
                               XPtrTorchIntArrayRef padding) {
  return torch::Tensor(
      lantern_nn_functional_pad_circular(input.get(), padding.get()));
}

// [[Rcpp::export]]
bool cpp_method_Tensor_is_sparse (torch::Tensor x) {
  return lantern_Tensor_is_sparse(x.get());
}

// [[Rcpp::export]]
bool cpp_method_Tensor_is_sparse_csr (torch::Tensor x) {
  return lantern_Tensor_is_sparse_csr(x.get());
}

// [[Rcpp::export]]
void torch_tensor_free(Rcpp::XPtr<torch::Tensor> x) {
  // Explicit release clears the external pointer before the R finalizer runs.
  // Remove its weak identity entry while the native tensor is still alive.
  if (x.get()) {
    lantern_tensor_set_pyobj(x->get(), nullptr);
  }
  x.release();
}
