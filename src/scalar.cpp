#include <torch.h>

// [[Rcpp::export]]
XPtrTorchScalar cpp_torch_scalar(SEXP x) {
  switch (TYPEOF(x)) {
    case INTSXP: {
      int i = Rcpp::as<int>(x);
      return XPtrTorchScalar(lantern_Scalar(&i, "int"));
    }
    case REALSXP: {
      double d = Rcpp::as<double>(x);
      return XPtrTorchScalar(lantern_Scalar(&d, "double"));
    }
    case LGLSXP: {
      bool b = Rcpp::as<bool>(x);
      return XPtrTorchScalar(lantern_Scalar(&b, "bool"));
    }
    case CHARSXP:
      Rcpp::stop("strings are not handled yet");
    default:
      Rcpp::stop("not handled");
  }
}

TorchScalarArgument::TorchScalarArgument(SEXP x) {
  int type = TYPEOF(x);
  if ((type == INTSXP || type == REALSXP || type == LGLSXP) && XLENGTH(x) == 1) {
    switch (type) {
      case INTSXP:
        initialize(LanternScalarKind::Integer, INTEGER_ELT(x, 0), 0);
        return;
      case REALSXP:
        initialize(LanternScalarKind::Double, 0, REAL_ELT(x, 0));
        return;
      case LGLSXP:
        initialize(LanternScalarKind::Logical, LOGICAL_ELT(x, 0) != 0, 0);
        return;
    }
  }

  // Preserve ordinary ownership for explicit scalar objects, tensor-derived
  // scalars, and all other existing conversion/error cases.
  owner_ = from_sexp_scalar(x);
  ptr_ = owner_.get();
}

void TorchScalarArgument::initialize(LanternScalarKind kind,
                                    std::int64_t integer, double real) {
  if (!lantern_Scalar_construct(storage_, sizeof(storage_), kind, integer, real)) {
    Rcpp::stop("Lantern scalar storage size or alignment is insufficient.");
  }
  ptr_ = storage_;
}

TorchScalarArgument::~TorchScalarArgument() {
  if (ptr_ == storage_) lantern_Scalar_destroy(ptr_);
}

// [[Rcpp::export]]
Rcpp::XPtr<XPtrTorchScalarType> cpp_torch_scalar_dtype(
    Rcpp::XPtr<XPtrTorchScalar> self) {
  XPtrTorchScalarType out = lantern_Scalar_dtype(self->get());
  return make_xptr<XPtrTorchScalarType>(out);
}

// [[Rcpp::export]]
int cpp_torch_scalar_to_int(Rcpp::XPtr<XPtrTorchScalar> self) {
  return lantern_Scalar_to_int(self->get());
}

// [[Rcpp::export]]
double cpp_torch_scalar_to_double(Rcpp::XPtr<XPtrTorchScalar> self) {
  return lantern_Scalar_to_double(self->get());
}

// [[Rcpp::export]]
float cpp_torch_scalar_to_float(Rcpp::XPtr<XPtrTorchScalar> self) {
  return lantern_Scalar_to_float(self->get());
}

// [[Rcpp::export]]
bool cpp_torch_scalar_to_bool(Rcpp::XPtr<XPtrTorchScalar> self) {
  return lantern_Scalar_to_bool(self->get());
}
