test_that("file installation ", {
  expect_false(is.null(get_install_libs_url()$libtorch))
  expect_false(is.null(get_install_libs_url()$liblantern))
})

test_that("unsupported CUDA selections fail before constructing download URLs", {
  skip_if_not(is_linux() || is_windows())
  withr::local_envvar(c(
    CUDA = "12.8", TORCH_CUDATOOLKIT = "FALSE",
    TORCH_URL = NA, LANTERN_URL = NA
  ))

  expect_error(libtorch_url(), "Unsupported CUDA version")
  expect_error(lantern_url(), "Unsupported CUDA version")
})

test_that("LibTorch and Lantern select the same CUDA build", {
  skip_if_not(is_linux() || is_windows())
  withr::local_envvar(c(
    CUDA = "13.2", TORCH_CUDATOOLKIT = "FALSE",
    TORCH_URL = NA, LANTERN_URL = NA,
    LANTERN_BASE_URL = "https://example.com/",
    TORCH_R_VERSION = "0.0.0"
  ))

  expect_match(libtorch_url(), "/cu132/")
  expect_match(libtorch_url(), "2.15.0%2Bcu132.zip", fixed = TRUE)
  expect_match(lantern_url(), "lantern-0.0.0+cu132", fixed = TRUE)
})

test_that("explicit CPU selection does not load a CUDA package", {
  skip_if_not(is_linux() || is_windows())
  withr::local_envvar(c(CUDA = "cpu", TORCH_CUDATOOLKIT = NA))

  expect_null(cuda_version_from_cudatoolkit())
  expect_identical(installation_kind(), "cpu")
})

test_that("installer provides an explicit message when target folder has read-only access", {
  skip_if_not(is_linux())
  withr::with_envvar(new = c("TORCH_INSTALL_DEBUG" = TRUE, "TORCH_HOME" = "/dev/mem"),  
    expect_error(
      torch:::inst_path(check_writable=TRUE),
      regexp = "cannot write into configured",
      fixed = TRUE
    )
  )
  
})
