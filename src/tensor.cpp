
#include <torch.h>

#include <algorithm>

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
torch::Tensor cpp_tensor_from_blob(SEXP data, SEXP context, SEXP deleter,
                                   std::vector<int64_t> shape,
                                   std::vector<int64_t> strides,
                                   XPtrTorchTensorOptions options) {
  for (SEXP x : {data, context, deleter}) {
    if (TYPEOF(x) != EXTPTRSXP) {
      Rcpp::stop("`data`, `context` and `deleter` must be external pointers.");
    }
  }
  void* data_ptr = R_ExternalPtrAddr(data);
  void* context_ptr = R_ExternalPtrAddr(context);
  auto deleter_fn =
      reinterpret_cast<void (*)(void*)>(R_ExternalPtrAddrFn(deleter));

  bool empty = std::find(shape.begin(), shape.end(), 0) != shape.end();
  if (data_ptr == nullptr && !empty) {
    Rcpp::stop("`data` is a NULL pointer.");
  }
  if (context_ptr == nullptr) {
    Rcpp::stop(
        "`context` is a NULL pointer. Has a tensor already taken ownership?");
  }
  if (deleter_fn == nullptr) {
    Rcpp::stop("`deleter` is a NULL pointer.");
  }

  void* out = lantern_from_blob_owned(
      data_ptr, shape.data(), shape.size(), strides.data(), strides.size(),
      options.get(), context_ptr, deleter_fn);
  // The tensor owns the context from here, even if wrapping it below fails.
  R_ClearExternalPtr(context);
  return torch::Tensor(out);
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

std::vector<int64_t> stride_from_dim(std::vector<int64_t> x) {
  auto ret = std::vector<int64_t>(x.size());
  ret[0] = 1;
  for (size_t i = 1; i < x.size(); i++) {
    ret[i] = ret[i - 1] * x[i - 1];
  }
  return ret;
}

torch::Tensor create_tensor_from_atomic(SEXP x, torch::Dtype cdtype) {
  torch::TensorOptions options = lantern_TensorOptions();
  options = lantern_TensorOptions_dtype(options.get(), cdtype.get());

  auto d = Rcpp::as<Rcpp::Nullable<std::vector<int64_t>>>(
      Rf_getAttrib(x, R_DimSymbol));
  auto dim = d.isNotNull() ? Rcpp::as<std::vector<int64_t>>(d)
                           : std::vector<int64_t>(1, LENGTH(x));
  auto strides = stride_from_dim(dim);

  torch::Tensor tensor = [&]() {
    if (TYPEOF(x) == NILSXP) {
      return lantern_from_blob(nullptr, &dim[0], dim.size(), &strides[0],
      strides.size(), options.get());  
    }

    return lantern_from_blob(r_dataptr_ro(x), &dim[0], dim.size(), &strides[0],
    strides.size(), options.get());
  }();
      
  if (dim.size() == 1) {
    // if we have a 1-dim vector contigous doesn't trigger a copy, and
    // would be unexpected.
    tensor = lantern_Tensor_clone(tensor.get());
  }
  tensor = lantern_Tensor_contiguous(tensor.get());

  return tensor;
}

torch::Tensor create_tensor_from_tensor(SEXP x) {
  torch::Tensor tensor = lantern_Tensor_clone(Rcpp::as<torch::Tensor>(x).get());
  return lantern_detach_tensor(tensor.get());
}

torch::Tensor create_tensor_from_any(SEXP x, torch::Dtype cdtype) {
  switch (TYPEOF(x)) {
  case EXTPTRSXP: {
    return create_tensor_from_tensor(x);
  }
  case CPLXSXP: {
    Rcpp::Function f = Rcpp::Environment::namespace_env("torch").find("tensor_to_complex");
    return Rcpp::as<torch::Tensor>(f(x));
  }
  default: {
    return create_tensor_from_atomic(x, cdtype);
  }
  }
}

// [[Rcpp::export]]
torch::Tensor torch_tensor_cpp(SEXP x, Rcpp::Nullable<torch::Dtype> dtype,
                               Rcpp::Nullable<torch::Device> device,
                               bool requires_grad, bool pin_memory) {
  torch::Dtype cdtype;
  torch::Dtype final_type;

  switch (TYPEOF(x)) {
    case INTSXP: {
      cdtype = lantern_Dtype_int32();
      final_type = dtype.isNull() ? torch::Dtype(lantern_Dtype_int64())
                                  : Rcpp::as<torch::Dtype>(dtype);
      break;
    }
    case REALSXP: {
      auto is_int64 = Rf_inherits(x, "integer64");
      cdtype = is_int64 ? lantern_Dtype_int64() : lantern_Dtype_float64();
      if (dtype.isNull()) {
        final_type = is_int64 ? lantern_Dtype_int64() : lantern_Dtype_float32();
      } else {
        final_type = Rcpp::as<torch::Dtype>(dtype);
      }
      break;
    }
    case LGLSXP: {
      cdtype = lantern_Dtype_int32();
      final_type = dtype.isNull() ? torch::Dtype(lantern_Dtype_bool())
                                  : Rcpp::as<torch::Dtype>(dtype);
      break;
    }
    case EXTPTRSXP: {
      if (Rf_inherits(x, "torch_tensor")) {
        cdtype = lantern_Tensor_dtype(Rcpp::as<torch::Tensor>(x).get());
        final_type = dtype.isNull() ? cdtype : Rcpp::as<torch::Dtype>(dtype);
        break;
      }
    }
    case CPLXSXP: {
      cdtype = lantern_Dtype_cdouble();
      final_type = dtype.isNull() ? torch::Dtype(lantern_Dtype_cfloat())
        : Rcpp::as<torch::Dtype>(dtype);
      break;
    }
    case NILSXP: {
      cdtype = lantern_Dtype_bool();
      final_type = dtype.isNull() ? torch::Dtype(lantern_Dtype_bool())
        : Rcpp::as<torch::Dtype>(dtype);
      break;
    }
    case RAWSXP: {
      cdtype = lantern_Dtype_byte();
      final_type = dtype.isNull() ? torch::Dtype(lantern_Dtype_byte())
        : Rcpp::as<torch::Dtype>(dtype);
      break;
    }
    default: {
      Rcpp::stop("R type not handled");
    }
  }

  // We now create the first tensor wrapping the R object. Here we use `cdtype`
  // For example when the SEXP is a logical vector, it actually store values as
  // int32 so we first create a int32 tensor and then cast to a boolean.
  auto tensor = create_tensor_from_any(x, cdtype);

  // We will now cast to the final options.
  torch::TensorOptions options = lantern_TensorOptions();
  options = lantern_TensorOptions_dtype(options.get(), final_type.get());
  if (device.isNotNull()) {
    options = lantern_TensorOptions_device(
        options.get(), Rcpp::as<torch::Device>(device).get());
  }
  options = lantern_TensorOptions_pinned_memory(options.get(), pin_memory);
  tensor = lantern_Tensor_to(tensor.get(), options.get());
  tensor = lantern_Tensor_set_requires_grad(tensor.get(), requires_grad);

  return tensor;
}

Rcpp::IntegerVector tensor_dimensions(torch::Tensor x) {
  int64_t ndim = lantern_Tensor_ndimension(x.get());
  Rcpp::IntegerVector dimensions(ndim);
  for (int i = 0; i < ndim; ++i) {
    dimensions[i] = lantern_Tensor_size(x.get(), i);
  }
  return dimensions;
}

Rcpp::List tensor_to_r_array_double(torch::Tensor x) {
  torch::Tensor ten = lantern_Tensor_contiguous(x.get());
  auto d_ptr = lantern_Tensor_data_ptr_double(ten.get());
  Rcpp::Vector<REALSXP> vec(d_ptr, d_ptr + lantern_Tensor_numel(ten.get()));
  return Rcpp::List::create(Rcpp::Named("vec") = vec,
                            Rcpp::Named("dim") = tensor_dimensions(x));
}

Rcpp::List tensor_to_r_array_uint8_t(torch::Tensor x) {
  torch::Tensor ten = lantern_Tensor_contiguous(x.get());
  auto d_ptr = lantern_Tensor_data_ptr_uint8_t(ten.get());
  Rcpp::Vector<RAWSXP> vec(d_ptr, d_ptr + lantern_Tensor_numel(ten.get()));
  return Rcpp::List::create(Rcpp::Named("vec") = vec,
                            Rcpp::Named("dim") = tensor_dimensions(x));
}

Rcpp::List tensor_to_r_array_int32_t(torch::Tensor x) {
  torch::Tensor ten = lantern_Tensor_contiguous(x.get());
  auto d_ptr = lantern_Tensor_data_ptr_int32_t(ten.get());
  Rcpp::Vector<INTSXP> vec(d_ptr, d_ptr + lantern_Tensor_numel(ten.get()));
  return Rcpp::List::create(Rcpp::Named("vec") = vec,
                            Rcpp::Named("dim") = tensor_dimensions(x));
}

Rcpp::List tensor_to_r_array_int64_t(torch::Tensor x) {
  torch::Tensor ten = lantern_Tensor_contiguous(x.get());
  auto d_ptr = lantern_Tensor_data_ptr_int64_t(ten.get());

  int64_t len = lantern_Tensor_numel(ten.get());
  Rcpp::NumericVector vec(len);  // storage vehicle we return them in

  // transfers values 'keeping bits' but changing type
  // using reinterpret_cast would get us a warning
  std::memcpy(&(vec[0]), d_ptr, len * sizeof(double));

  vec.attr("class") = "integer64";
  return Rcpp::List::create(Rcpp::Named("vec") = vec,
                            Rcpp::Named("dim") = tensor_dimensions(x));
}

Rcpp::List tensor_to_r_array_bool(torch::Tensor x) {
  torch::Tensor ten = lantern_Tensor_contiguous(x.get());
  auto d_ptr = lantern_Tensor_data_ptr_bool(ten.get());
  Rcpp::Vector<LGLSXP> vec(d_ptr, d_ptr + lantern_Tensor_numel(ten.get()));
  return Rcpp::List::create(Rcpp::Named("vec") = vec,
                            Rcpp::Named("dim") = tensor_dimensions(x));
}

// [[Rcpp::export]]
Rcpp::List cpp_as_array(Rcpp::XPtr<torch::Tensor> x) {
  
  std::string dtype = torch::string(lantern_Dtype_type(XPtrTorchDtype(lantern_Tensor_dtype(x->get())).get()));
  
  if (dtype == "Byte") {
    return tensor_to_r_array_uint8_t(*x.get());
  }

  if (dtype == "Int") {
    return tensor_to_r_array_int32_t(*x.get());
  }

  if (dtype == "Bool") {
    return tensor_to_r_array_bool(*x.get());
  }

  if (dtype == "Double") {
    return tensor_to_r_array_double(*x.get());
  }

  if (dtype == "Long") {
    return tensor_to_r_array_int64_t(*x.get());
  }

  torch::TensorOptions options = lantern_TensorOptions();

  if (dtype == "Float" || dtype == "Half") {
    options = lantern_TensorOptions_dtype(
        options.get(), XPtrTorchDtype(lantern_Dtype_float64()).get());
    return tensor_to_r_array_double(
        torch::Tensor(lantern_Tensor_to(x->get(), options.get())));
  }

  Rcpp::stop("dtype '" + dtype + "' not handled");
};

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
