test_that("file installation ", {
  expect_false(is.null(get_install_libs_url()$libtorch))
  expect_false(is.null(get_install_libs_url()$liblantern))
})

test_that("unsupported CUDA selections fail before constructing download URLs", {
  skip_if_not(is_linux() || is_windows())
  withr::local_envvar(c(
    CUDA = "12.7", TORCH_CUDATOOLKIT = "FALSE",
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

test_that("Linux CUDA 12 downloads the matching LibTorch and Lantern builds", {
  skip_if_not(is_linux())
  withr::local_envvar(c(
    TORCH_CUDATOOLKIT = "FALSE", TORCH_URL = NA, LANTERN_URL = NA,
    LANTERN_BASE_URL = "https://example.com/", TORCH_R_VERSION = "0.0.0"
  ))

  for (version in c("12.8", "12.9")) {
    withr::with_envvar(c(CUDA = version), {
      cuda <- sub(".", "", version, fixed = TRUE)
      expect_identical(as.character(libtorch_url()), paste0(
        "https://github.com/mlverse/libtorch-mac-m1/releases/download/LibTorch-for-R/",
        "libtorch-linux-cuda", cuda, "-Release-x86_64-v2.15.0.zip"
      ))
      expect_match(lantern_url(), paste0("lantern-0.0.0+cu", cuda), fixed = TRUE)
    })
  }
})

test_that("explicit CPU selection does not load a CUDA package", {
  skip_if_not(is_linux() || is_windows())
  withr::local_envvar(c(CUDA = "cpu", TORCH_CUDATOOLKIT = NA))

  expect_null(cuda_version_from_cudatoolkit())
  expect_identical(installation_kind(), "cpu")
})

test_that("ROCm version strings are identified without confusing CUDA", {
  expect_true(torch:::is_rocm_version("rocm10.0"))
  expect_false(torch:::is_rocm_version("13.2"))
  expect_false(torch:::is_rocm_version("cpu"))
  expect_false(torch:::is_rocm_version(""))
})

test_that("ROCm versions pass ROCm-specific validation, not CUDA validation", {
  expect_no_error(torch:::check_supported_rocm_version_linux("rocm10.0"))
  expect_error(torch:::check_supported_rocm_version_linux("rocm6.4"))
  expect_error(torch:::check_supported_rocm_version_linux("rocm5.0"))
  expect_no_error(torch:::check_supported_version("13.2", c("13.2")))
})

test_that("ROCm selection does not consult a cudatoolkit package", {
  skip_if_not(is_linux())
  with_mocked_bindings(
    requireNamespace = function(...) FALSE,
    .package = "base",
    {
      withr::with_envvar(list(CUDA = "rocm10.0", TORCH_CUDATOOLKIT = ""), {
        expect_null(torch:::cuda_version_from_cudatoolkit())
        expect_no_error(torch:::cuda_version_from_cudatoolkit())
        expect_identical(torch:::installation_kind(), "rocm10.0")
      })
    }
  )
})

test_that("TORCH_CUDATOOLKIT and CUDA=rocm10.0 conflict is detected", {
  skip_if_not(is_linux())
  withr::with_envvar(list(TORCH_CUDATOOLKIT = "13.2", CUDA = "rocm10.0"), {
    expect_error(torch:::cuda_version_from_cudatoolkit(), "conflicts with")
  })
})

test_that("ROCm system detection is skipped when ROCm paths are empty", {
  skip_if_not(is_linux())
  withr::with_envvar(list(ROCM_PATH = "", ROCM_HOME = ""), {
    expect_null(suppressMessages(torch:::rocm_version_from_system_linux()))
  })
})

test_that("ROCm libtorch URL is built for the supported rocm10.0 build", {
  skip_if_not(is_linux())
  withr::with_envvar(c(
    CUDA = "rocm10.0", TORCH_CUDATOOLKIT = "FALSE",
    TORCH_URL = NA, LANTERN_URL = NA
  ), {
    expect_match(torch:::libtorch_url(), "/rocm10.0/")
    expect_match(torch:::libtorch_url(), "2.15.0%2Brocm10.0.zip", fixed = TRUE)
  })
})

test_that("load_cudatoolkit_libs tolerates ROCm selections", {
  with_mocked_bindings(
    requireNamespace = function(...) FALSE,
    .package = "base",
    {
      with_mocked_bindings(
        cuda_version_from_cudatoolkit = function() "rocm10.0",
        .package = "torch",
        {
          expect_no_error(torch:::load_cudatoolkit_libs())
        }
      )
    }
  )
})

test_that("sitrep excludes ROCm builds from CUDA version checks", {
  detected_cuda <- "rocm10.0"
  expect_false(!is.null(detected_cuda) && !torch:::is_rocm_version(detected_cuda))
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
