#include <atomic>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <thread>

#define IMPORT_TORCH
#include <torch.h>

struct Blob {
  double* values;
};

static std::atomic<int> n_released{0};
static std::thread::id release_thread;
static std::unique_ptr<XPtrTorchTensor> held;

extern "C" {

static void blob_release(void* context) {
  Blob* blob = static_cast<Blob*>(context);
  std::free(blob->values);
  delete blob;
  release_thread = std::this_thread::get_id();
  n_released++;
}

static void blob_finalizer(SEXP context) {
  void* blob = R_ExternalPtrAddr(context);
  if (blob != nullptr) {
    R_ClearExternalPtr(context);
    blob_release(blob);
  }
}

SEXP blob_new(SEXP x) {
  size_t size = XLENGTH(x) * sizeof(double);
  Blob* blob = new Blob{static_cast<double*>(std::malloc(size))};
  std::memcpy(blob->values, REAL(x), size);

  SEXP out = PROTECT(Rf_allocVector(VECSXP, 3));
  SET_VECTOR_ELT(out, 0,
                 R_MakeExternalPtr(blob->values, R_NilValue, R_NilValue));
  SEXP context = R_MakeExternalPtr(blob, R_NilValue, R_NilValue);
  SET_VECTOR_ELT(out, 1, context);
  R_RegisterCFinalizer(context, blob_finalizer);
  SET_VECTOR_ELT(out, 2,
                 R_MakeExternalPtrFn(reinterpret_cast<DL_FUNC>(blob_release),
                                     R_NilValue, R_NilValue));
  UNPROTECT(1);
  return out;
}

SEXP blob_is_null(SEXP x) {
  return Rf_ScalarLogical(R_ExternalPtrAddr(x) == nullptr);
}

SEXP blob_null() { return R_MakeExternalPtr(nullptr, R_NilValue, R_NilValue); }

SEXP blob_released() { return Rf_ScalarInteger(n_released); }

SEXP blob_hold(SEXP x) {
  held.reset(new XPtrTorchTensor(from_sexp_tensor(x)));
  return R_NilValue;
}

SEXP blob_drop_in_thread() {
  std::thread([] { held.reset(); }).join();
  return Rf_ScalarLogical(release_thread != std::this_thread::get_id());
}
}
