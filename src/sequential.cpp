#include <torch.h>

namespace {

// R6 binds each method to a fresh environment but shares its implementation
// with the generator. A class name alone cannot identify a built-in layer.
bool original_method(SEXP fn, SEXP prototype, SEXP env) {
  if (TYPEOF(fn) != CLOSXP || TYPEOF(prototype) != CLOSXP) return false;
#if R_VERSION >= R_Version(4, 5, 0)
  return R_ClosureEnv(fn) == env &&
         R_ClosureBody(fn) == R_ClosureBody(prototype) &&
         R_ClosureFormals(fn) == R_ClosureFormals(prototype);
#else
  return CLOENV(fn) == env && BODY(fn) == BODY(prototype) &&
         FORMALS(fn) == FORMALS(prototype);
#endif
}

// Read ordinary bindings only. Never run an active binding while deciding
// whether to use the R implementation.
SEXP field(SEXP env, const char* name) {
#if R_VERSION < R_Version(4, 2, 0)
  // Older R versions cannot test for a binding without evaluating it.
  return R_NilValue;
#else
  SEXP key = Rf_install(name);
  if (!Rf_isEnvironment(env) || !R_existsVarInFrame(env, key) ||
      R_BindingIsActive(key, env)) return R_NilValue;
#if R_VERSION >= R_Version(4, 5, 0)
  return R_getVarEx(key, env, FALSE, R_NilValue);
#else
  return Rf_findVarInFrame(env, key);
#endif
#endif
}

bool ordinary_tensor(SEXP x) {
  if (TYPEOF(x) != EXTPTRSXP || !R_ExternalPtrAddr(x)) return false;
  SEXP cls = Rf_getAttrib(x, R_ClassSymbol);
  return Rf_length(cls) == 2 && STRING_ELT(cls, 0) == Rf_mkChar("torch_tensor") &&
         STRING_ELT(cls, 1) == Rf_mkChar("R7");
}

bool numeric_option(SEXP x, int max_length = 2) {
  return (TYPEOF(x) == INTSXP || TYPEOF(x) == REALSXP) &&
         !Rf_isObject(x) && XLENGTH(x) > 0 && XLENGTH(x) <= max_length;
}

bool flag(SEXP x, int value) {
  return TYPEOF(x) == LGLSXP && !Rf_isObject(x) && XLENGTH(x) == 1 &&
         LOGICAL_ELT(x, 0) == value;
}

using Tensor = torch::Tensor;
using Forward = std::function<Tensor(const Tensor&)>;

Forward prepare_layer(SEXP fn, SEXP methods) {
  if (TYPEOF(fn) != CLOSXP) return {};
  SEXP m = Rf_getAttrib(fn, Rf_install("module"));
  SEXP env = field(m, ".__enclos_env__");
  SEXP priv = field(env, "private");
  if (!Rf_isEnvironment(priv) || field(env, "self") != m) return {};
#if R_VERSION >= R_Version(4, 2, 0)
  if (R_existsVarInFrame(priv, Rf_install("find_method"))) return {};
#endif

  SEXP params = field(priv, "parameters_");
  SEXP buffers = field(priv, "buffers_");
  SEXP children = field(priv, "modules_");
  if (TYPEOF(params) != VECSXP || TYPEOF(buffers) != VECSXP ||
      TYPEOF(children) != VECSXP || XLENGTH(buffers) || XLENGTH(children))
    return {};

  auto matches = [&](const char* name) {
    SEXP cls = Rf_getAttrib(fn, R_ClassSymbol);
    return TYPEOF(cls) == STRSXP && XLENGTH(cls) > 0 &&
           STRING_ELT(cls, 0) == Rf_mkChar(name) &&
           original_method(fn, field(methods, name), env);
  };
  auto get = [&](const char* name) { return field(m, name); };
  using Array = XPtrTorchIntArrayRef;

  if (matches("nn_linear") || matches("nn_conv2d")) {
    SEXP names = Rf_getAttrib(params, R_NamesSymbol);
    if (XLENGTH(params) != 2 || Rf_length(names) != 2 ||
        STRING_ELT(names, 0) != Rf_mkChar("weight") ||
        STRING_ELT(names, 1) != Rf_mkChar("bias")) return {};
    for (int i = 0; i < 2; ++i) {
      SEXP p = VECTOR_ELT(params, i);
      if (TYPEOF(p) != EXTPTRSXP || !R_ExternalPtrAddr(p) ||
          !Rf_inherits(p, "torch_tensor")) return {};
    }
    Tensor weight(VECTOR_ELT(params, 0));
    torch::optional::Tensor bias(VECTOR_ELT(params, 1));
    if (matches("nn_linear")) {
      return [=](const Tensor& x) {
        return Tensor(lantern_linear_tensor_tensor_tensor(
            x.get(), weight.get(), bias.get()));
      };
    }
    SEXP mode = get("padding_mode");
    if (!original_method(get("conv_forward_"), field(methods, "conv_forward_"), env) ||
        TYPEOF(mode) != STRSXP || XLENGTH(mode) != 1 ||
        STRING_ELT(mode, 0) != Rf_mkChar("zeros")) return {};
    SEXP s = get("stride"), p = get("padding"), d = get("dilation"), g = get("groups");
    if (!numeric_option(s) || !numeric_option(p) || !numeric_option(d) ||
        !numeric_option(g, 1)) return {};
    Array stride(s), padding(p), dilation(d);
    XPtrTorchint64_t groups(g);
    return [=](const Tensor& x) {
      return Tensor(lantern_conv2d_tensor_tensor_tensor_intarrayref_intarrayref_intarrayref_intt(
          x.get(), weight.get(), bias.get(), stride.get(), padding.get(),
          dilation.get(), groups.get()));
    };
  }

  if (XLENGTH(params)) return {};
  if (matches("nn_relu") && flag(get("inplace"), 0)) {
    return [](const Tensor& x) { return Tensor(lantern_relu_tensor(x.get())); };
  }
  if (matches("nn_max_pool2d") && flag(get("return_indices"), 0)) {
    SEXP k = get("kernel_size"), s = get("stride"), p = get("padding");
    SEXP d = get("dilation"), c = get("ceil_mode");
    if (!numeric_option(k) || !numeric_option(s) || !numeric_option(p) ||
        !numeric_option(d) || !(flag(c, 0) || flag(c, 1))) return {};
    Array kernel(k), stride(s), padding(p), dilation(d);
    XPtrTorchbool ceil_mode(c);
    return [=](const Tensor& x) {
      return Tensor(lantern_max_pool2d_tensor_intarrayref_intarrayref_intarrayref_intarrayref_bool(
          x.get(), kernel.get(), stride.get(), padding.get(), dilation.get(), ceil_mode.get()));
    };
  }
  if (matches("nn_adaptive_avg_pool2d")) {
    SEXP size = get("output_size");
    if (!numeric_option(size)) return {};
    Array output(size);
    return [=](const Tensor& x) {
      return Tensor(lantern_adaptive_avg_pool2d_tensor_intarrayref(x.get(), output.get()));
    };
  }
  if (matches("nn_flatten") &&
      field(methods, "flatten") == field(field(methods, "tensor"), "flatten")) {
    SEXP s = get("start_dim"), e = get("end_dim");
    if (!numeric_option(s, 1) || !numeric_option(e, 1)) return {};
    if (Rf_asReal(s) == 0 || Rf_asReal(e) == 0) return {};
    XPtrTorchindex_int64_t start(s), end(e);
    return [=](const Tensor& x) mutable {
      return Tensor(lantern_flatten_tensor_intt_intt(x.get(), start.get(), end.get()));
    };
  }
  return {};
}

}  // namespace

// Keep intermediate tensors native. Prepare every layer before executing
// any of them so a fallback can never replay a partially executed forward.
// [[Rcpp::export(rng = false)]]
SEXP cpp_nn_sequential(SEXP modules, SEXP input, SEXP methods) {
  if (TYPEOF(modules) != VECSXP) return R_NilValue;
  // Only built-in methods are known to force their input. Force it before
  // reading any live parameters, as the promise can update the model.
  if (XLENGTH(modules) == 0) return R_NilValue;
  SEXP first = VECTOR_ELT(modules, 0);
  if (TYPEOF(first) != CLOSXP) return R_NilValue;
  SEXP cls = Rf_getAttrib(first, R_ClassSymbol);
  if (TYPEOF(cls) != STRSXP || XLENGTH(cls) == 0) return R_NilValue;
  SEXP module = Rf_getAttrib(first, Rf_install("module"));
  if (!original_method(first, field(methods, CHAR(STRING_ELT(cls, 0))),
                       field(module, ".__enclos_env__"))) return R_NilValue;
  Rcpp::Function force_input(input);
  Rcpp::RObject value = force_input();
  if (!ordinary_tensor(value)) return R_NilValue;

  std::vector<Forward> layers;
  layers.reserve(XLENGTH(modules));
  for (R_xlen_t i = 0; i < XLENGTH(modules); ++i) {
    auto layer = prepare_layer(VECTOR_ELT(modules, i), methods);
    if (!layer) return R_NilValue;
    layers.push_back(std::move(layer));
  }
  Tensor x(static_cast<SEXP>(value));
  for (const auto& layer : layers) x = layer(x);
  return x;
}
