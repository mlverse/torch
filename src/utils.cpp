#include <torch.h>

#include <algorithm>

// [[Rcpp::export]]
Rcpp::XPtr<std::nullptr_t> cpp_nullptr() {
  return make_xptr<std::nullptr_t>(nullptr);
}

// [[Rcpp::export]]
Rcpp::XPtr<std::nullptr_t> cpp_nullopt() {
  return make_xptr<std::nullptr_t>(nullptr);
}

// [[Rcpp::export]]
XPtrTorchTensor cpp_tensor_undefined() {
  return XPtrTorchTensor(lantern_Tensor_undefined());
}

extern thread_local bool tracing_r_function;

namespace {
enum class IndexCheck { general, mixed, positive };

// Validation already synchronizes CUDA to report zero indices immediately.
// For short Long vectors, inspect at most 8 KiB in one transfer instead of
// launching comparison and reduction kernels and transferring a scalar.
IndexCheck check_small_indices(const torch::Tensor& t) {
  if (tracing_r_function) return IndexCheck::general;
  auto n = lantern_Tensor_numel(t.get());
  if (n == 0 || n > 1024 || !lantern_Tensor_is_contiguous(t.get()))
    return IndexCheck::general;
  torch::Dtype dtype(lantern_Tensor_dtype(t.get()));
  std::string type = torch::string(lantern_Dtype_type(dtype.get()));
  if (type != "Long" || lantern_Tensor_has_names(t.get()))
    return IndexCheck::general;

  torch::Device device(lantern_Tensor_device(t.get()));
  auto name = lantern_Device_type(device.get());
  bool cpu = std::strcmp(name, "cpu") == 0;
  bool cuda = std::strcmp(name, "cuda") == 0;
  lantern_const_char_delete(name);
  if (!cpu && !cuda) return IndexCheck::general;
  XPtrTorchbool negative_view(lantern_Tensor_is_neg_tensor(t.get()));
  if (lantern_bool_get(negative_view.get())) return IndexCheck::general;

  auto host = t;
  if (cuda) {
    torch::Device target(lantern_Device("cpu", 0, false));
    torch::TensorOptions options(lantern_TensorOptions());
    options = lantern_TensorOptions_device(options.get(), target.get());
    options = lantern_TensorOptions_dtype(options.get(), dtype.get());
    host = lantern_Tensor_to(t.get(), options.get());
  }
  auto data = lantern_Tensor_data_ptr_int64_t(host.get());
  bool positive = true;
  for (int64_t i = 0; i < n; ++i) {
    if (data[i] == 0) Rcpp::stop("Indexing starts at 1 but found a 0.");
    if (data[i] < 0) positive = false;
  }
  return positive ? IndexCheck::positive : IndexCheck::mixed;
}
}  // namespace

// [[Rcpp::export]]
XPtrTorchTensor to_index_tensor(XPtrTorchTensor t) {
  auto check = check_small_indices(t);
  if (check == IndexCheck::positive) {
    int value = 1;
    XPtrTorchScalar one(lantern_Scalar(&value, "int"));
    return lantern_Tensor_sub_tensor_scalar_scalar(t.get(), one.get(), one.get());
  }
  if (check == IndexCheck::general && lantern_Tensor_has_any_zeros(t.get())) {
    Rcpp::stop("Indexing starts at 1 but found a 0.");
  }

  // Positive indices are one-based; negative indices are already zero-based.
  int zero = 0;
  XPtrTorchScalar zero_scalar = lantern_Scalar((void*)&zero, "int");
  XPtrTorchTensor sign = lantern_Tensor_ge_tensor_scalar(t.get(), zero_scalar.get());

  // cast from bool to int
  XPtrTorchTensorOptions options = lantern_TensorOptions();
  options = lantern_TensorOptions_dtype(
      options.get(), XPtrTorchDtype(lantern_Dtype_int64()).get());
  sign = lantern_Tensor_to(sign.get(), options.get());

  // create a 1 scalar
  int al = 1;
  XPtrTorchScalar alpha =
      lantern_Scalar((void*)&al, std::string("int").c_str());
  XPtrTorchTensor zero_index =
      lantern_Tensor_sub_tensor_tensor_scalar(t.get(), sign.get(), alpha.get());

  return zero_index;
}

// [[Rcpp::export]]
bool cpp_torch_namespace__use_cudnn_rnn_flatten_weight() {
  return lantern__use_cudnn_rnn_flatten_weight();
}

// [[Rcpp::export]]
void cpp_torch_namespace__store_main_thread_id() {
  // called upon package load to remember the thread ID of the main thread
  main_thread_id();
}

std::thread::id main_thread_id() noexcept {
  static const auto tid = std::this_thread::get_id();

  return tid;
}

// [[Rcpp::export]]
Rcpp::List transpose2(Rcpp::List x) {
  auto templ = Rcpp::as<Rcpp::List>(x[0]);
  const auto num_elements = templ.length();

  const auto size = x.length();
  std::vector<Rcpp::List> out;

  for (R_xlen_t i = 0; i < num_elements; i++) {
    out.push_back(Rcpp::List(size));
  }

  for (R_xlen_t j = 0; j < size; j++) {
    if (Rf_isNull(x[j])) {
      Rcpp::stop("NULL is not allowed. Expected a list.");
    }
    auto el = Rcpp::as<Rcpp::List>(x[j]);
    for (R_xlen_t i = 0; i < num_elements; i++) {
      out[i][j] = el[i];
    }
  }

  Rcpp::List ret;
  for (R_xlen_t i = 0; i < num_elements; i++) {
    ret.push_back(out[i]);
  }

  ret.names() = templ.names();

  return ret;
}

// [[Rcpp::export]]
torch::string cpp_torch_show_config () {
  return torch::string(lantern_torch_show_config());
}

// [[Rcpp::export]]
torch::string cpp_torch_parallel_info () {
  return torch::string(lantern_torch_parallel_info());
}
