#include <lantern/lantern.h>
#include <torch.h>
#include <thread>
#include "translate_messages.h"

using namespace Rcpp;

// Defined in autograd.cpp - stores the longjump token when catching LongjumpException
extern SEXP g_longjump_token;

// Resume R longjump if a token was stored. Does not return if longjump is resumed.
void maybe_resume_longjump()
{
  if (g_longjump_token != R_NilValue) {
    SEXP token = g_longjump_token;
    g_longjump_token = R_NilValue;
    ::R_ReleaseObject(token);
    ::R_ContinueUnwind(token);
    // R_ContinueUnwind does not return
  }
}

void lantern_host_handler()
{
  if (std::this_thread::get_id() != main_thread_id()) {
    return;
  }
  if (lanternLastError() != NULL) {
    std::string last = lanternLastError();
    lanternLastErrorClear();

    maybe_resume_longjump();

    std::string error_msg = translate_error_message(std::string(last.c_str()));

    throw Rcpp::exception(error_msg.c_str());
  }
}

bool lantern_loaded = false;
void check_lantern_loaded ()
{
  if (!lantern_loaded)
  {
    throw std::runtime_error("Lantern is not loaded. Please use `install_torch()` to install additional dependencies.");
  }
}

// [[Rcpp::export]]
void cpp_lantern_configure(int log) {
  lanternConfigure(log);
}

// [[Rcpp::export]]
std::string cpp_lantern_version() {
  return std::string(lanternVersion());
}

lantern_scalar_argument::Construct construct_scalar_argument = nullptr;
lantern_scalar_argument::Destroy destroy_scalar_argument = nullptr;

// [[Rcpp::export]]
void cpp_lantern_init(std::string path) {
  std::string error;
  if (!lanternInit(path, &error))
    Rcpp::stop(error);

  // These entry points were added after the first LibTorch 2.15 binaries.
  // A missing symbol is expected when loading an older compatible Lantern.
  std::string ignored;
  bool can_construct = laternLoadSymbol(
      pLibrary, "_lantern_scalar_construct_v1",
      reinterpret_cast<void**>(&construct_scalar_argument), &ignored);
  bool can_destroy = laternLoadSymbol(
      pLibrary, "_lantern_scalar_destroy_v1",
      reinterpret_cast<void**>(&destroy_scalar_argument), &ignored);
  if (!can_construct || !can_destroy) {
    construct_scalar_argument = nullptr;
    destroy_scalar_argument = nullptr;
  }
}

// [[Rcpp::export]]
void cpp_lantern_test() {
  lanternTest();
}

// [[Rcpp::export]]
bool cpp_lantern_has_error() {
  const char* pLast = lanternLastError();
  return pLast != NULL;
}

// [[Rcpp::export]]
std::string cpp_lantern_last_error() {
  const char* pError = lanternLastError();
  if (pError == NULL)
    return std::string("");
  
  return std::string(pError);
}

// [[Rcpp::export]]
void cpp_lantern_error_clear() {
  lanternLastErrorClear();
}
