blob_lib <- new.env()

# Stands in for a package that provides memory from C.
local_blob_lib <- function() {
  skip_on_cran()
  if (!is.null(blob_lib$dll)) {
    return(invisible())
  }
  skip_if(!nzchar(Sys.which("make")), "No build tools available")

  dir <- tempfile("blob")
  dir.create(dir)
  file.copy(test_path("blob.cpp"), dir)
  include <- c(
    system.file("include", package = "torch"),
    system.file("include", package = "Rcpp")
  )
  withr::local_envvar(
    PKG_CPPFLAGS = paste0("-I", shQuote(include), collapse = " ")
  )
  lib <- file.path(dir, paste0("blob", .Platform$dynlib.ext))
  callr::rcmd(
    "SHLIB", c("-o", basename(lib), "blob.cpp"),
    wd = dir, fail_on_status = TRUE
  )
  blob_lib$dll <- dyn.load(lib)
  invisible()
}

blob_call <- function(name, ...) {
  .Call(getNativeSymbolInfo(name, blob_lib$dll)$address, ...)
}

# Collects first, so that blobs of earlier tests are not counted later.
blob_released <- function() {
  gc()
  blob_call("blob_released")
}
