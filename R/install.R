branch <- "main"
torch_version <- "2.15.0"

#' Install Torch
#'
#' Installs Torch and its dependencies.
#'
#' @param reinstall Re-install Torch even if its already installed?
#' @param ... Currently unused.
#' @param .inform_restart if `TRUE` and running in an `interactive()` session, after
#'   installation it will print a message to inform the user that the session must
#'   be restarted for torch to work correctly.
#' 
#' @details
#' This function is mainly controlled by environment variables that can be used
#' to override the defaults:
#' 
#' - `TORCH_HOME`: the installation path. By default dependencies are installed
#'    within the package directory. Eg what's given by `system.file(package="torch")`.
#' - `TORCH_URL`: A URL, path to a ZIP file or a directory containing a LibTorch version.
#'    Files will be installed/copied to the `TORCH_HOME` directory.
#' - `LANTERN_URL`: Same as `TORCH_URL` but for the Lantern library.
#' - `TORCH_INSTALL_DEBUG`: Setting it to 1, shows debug log messages during installation.
#' - `PRECXX11ABI`: DEPRECATED. No longer has effects.
#'    Setting it to `1` will will trigger the installation of
#'    a Pre-cxx11 ABI installation of LibTorch. This can be useful in environments with
#'    older versions of GLIBC like CentOS7 and older Debian/Ubuntu versions.
#' - `LANTERN_BASE_URL`: The base URL for lantern files. This allows passing a directory
#'   where lantern binaries are located. The filename is then constructed as usual.
#' - `TORCH_COMMIT_SHA`: torch repository commit sha to be used when querying lantern
#'   uploads. Set it to `'none'` to avoid looking for build for that commit and 
#'   use the latest build for the branch.
#' - `CUDA`: We try to automatically detect the CUDA version installed in your system,
#'   but you might want to manually set it here. You can also disable CUDA installation
#'   by setting it to 'cpu'. To install the AMD GPU ROCm backend (Linux x86_64 only),
#'   set it to `'rocm<version>'`, e.g. `'rocm10.0'`. This downloads the ROCm-enabled
#'   libtorch from PyTorch and the matching lantern binary. For LibTorch 2.15.0,
#'   only ROCm 10.0 is supported.
#' - `ROCM_PATH` / `ROCM_HOME`: Conventional path where ROCm is installed on the system
#'   (e.g. `/opt/rocm`). Used by auto-detection when `CUDA` is not set.
#' - `TORCH_R_VERSION`: The R torch version. It's unlikely that you need to change it,
#'   but it can be useful if you don't have the R package installed, but want to
#'   install the dependencies.
#' 
#' The \code{TORCH_INSTALL} environment
#' variable can be set to \code{0} to prevent auto-installing torch and \code{TORCH_LOAD} set to \code{0}
#' to avoid loading dependencies automatically. These environment variables are meant for advanced use
#' cases and troubleshooting only.
#' When timeout error occurs during library archive download, or length of downloaded files differ from
#' reported length, an increase of the \code{timeout} value should help.
#' 
#' @export
install_torch <- function(reinstall = FALSE, ..., .inform_restart = TRUE) {
  have_installed <- !torch_is_installed() || reinstall
  
  liblantern <- lantern_url()
  libtorch <- libtorch_url()

  install_lib("torch", libtorch, reinstall)
  install_libtorch_cudnn(libtorch)
  install_lib("lantern", liblantern, reinstall)
  
  if (.inform_restart && have_installed && interactive()) {
    cli_inform(c(
      v = "torch dependencies have been installed.",
      i = "You must restart your session to use {.pkg torch} correctly."
    ))
  }
  
  return(invisible(TRUE))
}

#' A simple exported version of install_path
#' Returns the torch installation path.
#' @param check_writable If `TRUE`, checks if the installation path is writable.
#' @export
torch_install_path <- function(check_writable = FALSE) {
 normalizePath(inst_path(check_writable = check_writable), mustWork = FALSE)
}

.torch_can_load <- NULL
#' Verifies if torch is installed
#' @param recheck If `TRUE`, forces rechecking if torch can be loaded in a spearate R process.
#' still respects the `TORCH_VERIFY_LOAD` env var.
#' @importFrom callr r
#' @importFrom cli cli_warn cli_inform
#' @export
#' @returns TRUE if torch is installed and can be loaded, FALSE otherwise.
torch_is_installed <- function(recheck=FALSE) {
  install_path <- torch_install_path()

  if (!lib_is_installed("lantern", install_path)) {
    return(FALSE)
  }
  
  if(!lib_is_installed("torch", install_path)) {
    return(FALSE)
  }

  should_verify <- Sys.getenv("TORCH_VERIFY_LOAD", "TRUE") == "TRUE"

  if (!should_verify) {
    # if we should not verify, we just return TRUE here
    return(TRUE)
  }

  # already verified, short circuit
  if (!recheck && is.logical(.torch_can_load)) {
    return(.torch_can_load)
  }

  # verify if torch can be loaded
  .torch_can_load <<- tryCatch({
    out <- suppressWarnings(system2(
      rscript_exe(),
      args = "-",
      input = c(
        "Sys.setenv(TORCH_VERIFY_LOAD='no')",
        sprintf("Sys.setenv(TORCH_HOME=r'{%s}')", install_path),
        sprintf(".libPaths(c(r'{%s}', .libPaths()))", dirname(install_path)),
        "torch::torch_tensor(1)",
        "TRUE"
      ),
      stderr = TRUE,
      stdout = TRUE
    ))

    if (attr(out, "status") %||% 0L != 0L) {
      stop(paste(out, collapse = "\n"))
    }

    TRUE
  }, error = function(err) {
    cli_inform(c(
      "Torch libraries are installed but loading them was unsuccessful.",
      "Please reinstall torch with {.code install_torch(reinstall = TRUE)}",
      "You can disable this check by setting {.envvar TORCH_VERIFY_LOAD} to {.val FALSE}",
      "Torch libraries installed in: {.path {install_path}}.",
      conditionMessage(err)
    ))

    FALSE
  })
  
  # return the result of the verification
  .torch_can_load
}

rscript_exe <- function() {
  file.path(
    R.home("bin"),
    if (is_windows()) "Rscript.exe" else "Rscript"
  )
}

is_windows <- function() identical(.Platform$OS.type, "windows")

install_lib <- function(libname, url, reinstall = FALSE) {
  inst_path <- torch_install_path(check_writable = TRUE)
  installer_message(c(
    "We are now proceeding to download and installing lantern and torch.",
    "The installation path is: {.path {inst_path}}"
  ))
  
  if (lib_is_installed(libname, inst_path) && !reinstall) {
    installer_message(c(
      "An installation of {.strong {libname}} already exists.",
      "Found file at {.path {inst_path}}."
    ))
    return(invisible(TRUE))
  }
  
  # The library URL can be 3 different things:
  # - real URL
  # - path to a zip file containing the library
  # - path to a directory containing the files to be installed. 
  if (is_url(url)) {
    tmp <- tempfile(fileext = ".zip")
    file.create(tmp)
    on.exit({file.remove(tmp)}, add = TRUE)
    
    download_file(url = url, destfile = tmp)
    url <- tmp
  }
  
  if (grepl("\\.zip$", url) && file.exists(url)) {
    tmp_ex <- tempfile()
    dir.create(tmp_ex)
    on.exit({unlink(tmp_ex)}, add = TRUE)
    
    utils::unzip(url, exdir = tmp_ex)
    url <- tmp_ex
  }

  if (dir.exists(url)) {
    # sometimes the extracted dir includes another directory that contains the
    # library within it.
    if (!lib_is_installed(libname, url)) {
      dirs <- list.files(url, full.names = TRUE)
      if (length(dirs) == 1) {
        url <- dirs
      }
    }
    
    # this where the installation actually happens
    if (lib_is_installed(libname, url)) {
      if (!dir.exists(inst_path)) {
        dir.create(inst_path, recursive = TRUE)
      }
      
      file.copy(
        from = dir(url, full.names = TRUE),
        to = file.path(inst_path, ""),
        recursive = TRUE
      )
    }
  }
  
  if (lib_is_installed(libname, inst_path)) {
    return(invisible(TRUE))
  } 
  
  cli_abort(c(
    "Installation failed.",
    "Could not install {.strong {libname}} from {.val {url}}."
  ))
}

# LibTorch 2.15's Linux CUDA 13.2 archive contains the cuDNN dispatcher
# but omits the libraries it loads on demand (for example, for CUDA RNNs).
# Use the matching cuDNN release used to build LibTorch.
install_libtorch_cudnn <- function(libtorch) {
  if (!is_linux() || as.character(libtorch) != paste0(
    "https://download.pytorch.org/libtorch/cu132/",
    "libtorch-shared-with-deps-2.15.0%2Bcu132.zip"
  )) {
    return(invisible(NULL))
  }

  lib_path <- file.path(torch_install_path(check_writable = TRUE), "lib")
  components <- c(
    "adv", "cnn", "engines_precompiled", "engines_runtime_compiled",
    "engines_tensor_ir", "ext", "graph", "heuristic", "ops"
  )
  files <- paste0("libcudnn_", components, ".so.9")
  missing <- files[!file.exists(file.path(lib_path, files))]
  if (length(missing) == 0L) {
    return(invisible(NULL))
  }

  archive <- tempfile(fileext = ".zip")
  on.exit(unlink(archive))
  download_file(
    paste0(
      "https://files.pythonhosted.org/packages/ac/1b/",
      "ea72dd62f26ce3e0a7870b85148b75a5987507629b712deebeb87f7cce9a/",
      "nvidia_cudnn_cu13-9.26.0.51-py3-none-manylinux_2_27_x86_64.whl"
    ),
    archive
  )
  utils::unzip(
    archive,
    files = paste0("nvidia/cudnn/lib/", missing),
    junkpaths = TRUE,
    exdir = lib_path
  )
  if (!all(file.exists(file.path(lib_path, files)))) {
    cli_abort("Installation failed: missing cuDNN runtime libraries.")
  }

  invisible(NULL)
}

lib_is_installed <- function(libname, install_path) {
  if (file.exists(file.path(install_path, "lib", lib_name(libname))))
    return(TRUE)
  
  if (file.exists(file.path(install_path, "lib64", lib_name(libname))))
    return(TRUE)
  
  if (file.exists(file.path(install_path, "bin", lib_name(libname))))
    return(TRUE)
  
  FALSE
}

inst_path <- function(check_writable = FALSE) {
  install_path <- Sys.getenv("TORCH_HOME")
  if (nzchar(install_path)) {    
    if (!check_writable) {
      return(install_path)
    }

    if (can_write_into(install_path)) {
      return(install_path)
    } else {
      cli_abort(c(
        "x" = "{.pkg torch} cannot write into configured {.var TORCH_HOME} {.path {install_path}}.",
        "i" = "Please configure {.var TORCH_HOME} to be one of {.val {(.libPaths())}}"
      ))
    }
  }
  install_path <- system.file("", package = "torch")
  if (!check_writable) {
    return(install_path)
  }
  
  if (can_write_into(install_path)) {
    return(install_path)
  } else {
    cli_abort(c("x" = "{.pkg torch} cannot write into {.path {install_path}}.",
                "i" = "Please configure a {.var TORCH_HOME} variable with a writable folder",
                " " = "and run {.fn install_torch()} again",
                "i" = "Or run R under the {.emph root} user {.strong once} to perform the {.fn install_torch()} ",
                " " = "if you use system level package manager like {.pkg r2u}"))
  }
}

libtorch_url <- function() {
  url <- Sys.getenv("TORCH_URL", "")
  
  if (nzchar(url))
    return(url)
  
  if (is_macos()) {
    arch <- architecture()
    url <- glue::glue("https://github.com/mlverse/libtorch-mac-m1/releases/download/LibTorch-for-R/libtorch-{arch}-v{torch_version}.zip") 
  }
  kind <- installation_kind()
  if (is_windows()) {
    url <- glue::glue("https://download.pytorch.org/libtorch/{kind}/libtorch-win-shared-with-deps-{torch_version}%2B{kind}.zip")
  }
  if (is_linux()) {
    if (kind %in% c("cu128", "cu129")) {
      cuda <- sub("^cu", "", kind)
      url <- glue::glue("https://github.com/mlverse/libtorch-mac-m1/releases/download/LibTorch-for-R/libtorch-linux-cuda{cuda}-Release-x86_64-v{torch_version}.zip")
    } else {
      url <- glue::glue("https://download.pytorch.org/libtorch/{kind}/libtorch-shared-with-deps-{torch_version}%2B{kind}.zip")
    }
  }
  
  installer_message(c(
    "LibTorch will be downloaded from:",
    "{.url {url}}"
  ))
  
  url
}

lantern_url <- function() {
  url <- Sys.getenv("LANTERN_URL", "")
  
  # If a `LANTERN_URL` is set we use it for the download.
  if (url != "")
    return(url)
  
  # Otherwise we construct it from available information
  # file name we want to download has the following format:
  # lantern-<pkg-version>+<cpu|cu113>+<arch>+<precxx11>-<os>.zip
  pkg_version <- torch_r_version()
  kind <- installation_kind()
  arch <- architecture()
  os <- os_name()
  
  fname <- paste0("lantern-", pkg_version, "+", kind)
  if (is_linux() || is_macos()) {
    fname <- paste0(fname, "+", arch)
  }
  
  fname <- paste0(fname, "-", os, ".zip")
  
  # we now query the base URL for that file name. There are 2 cases:
  # the package has been installed with remotes::install_github()
  # in this case the RemoteSha is stored in the package description and
  # we can install directly from it.
  # In the other cases, we download the latest version of the 'branch' variable.
  base_url <- Sys.getenv("LANTERN_BASE_URL", "")

  if (!nzchar(base_url)) {
    base_url <- "https://torch-cdn.mlverse.org/binaries/"
  
    remote_sha <- Sys.getenv("TORCH_COMMIT_SHA", "")
    if (remote_sha == "none") {
      remote_sha <- NA # if the user explicitly set it to none, we won't search for the SHA
    } else if (!nzchar(remote_sha)) {
      remote_sha <- desc::desc(package = "torch")$get("RemoteSha")  
      
      # pak adds the package version as the remote_sha when installing from
      # CRAN which breaks our assumption that it's always a commit sha. 
      # We identify this case and manually remove it.
      if (is_package_version(remote_sha)) {
        remote_sha <- NA
      }
    }
    
    if (is.na(remote_sha)) {
      installer_message(c(
        "Could not find the SHA of the commit that installed the package.",
        "Using the latest build for the specified branch: {.val {branch}}."
      ))
      base_url <- paste0(base_url, "refs/heads/", branch, "/latest/")
    } else {
      installer_message(c(
        "Could find the SHA of the commit that installed the package.",
        "SHA: {.val {remote_sha}}."
      ))
      base_url <- paste0(base_url, remote_sha, "/")
    }
  }

  final_url <- paste0(base_url, fname)

  if (is_url(final_url)) {
    final_url <- utils::URLencode(final_url)
  }

  installer_message(c(
    "Lantern will be downloaded from the following URL:",
    "{.url {final_url}}"
  ))
  
  final_url
}

torch_r_version <- function() {
  version <- Sys.getenv("TORCH_R_VERSION", unset = "")
  if (version != "") return(version)
  
  as.character(utils::packageVersion("torch"))
}

os_name <- function() {
  os <- Sys.info()["sysname"]
  if (!grepl('windows', os, ignore.case = TRUE)) {
    os
  } else {
    "win64"
  }
}

architecture <- function() {
  arch <- Sys.info()["machine"]

  if (!is_x86_64(arch) && (!is_macos())) {
    cli_abort("Architecture {.val {arch}} is not supported in this OS.")
  }
  
  if ((!is_arm64(arch)) && (!is_x86_64(arch))) {
    cli_abort("Unsupported architecture {.val {arch}}.")
  }
  
  installer_message("Architecture is {.val {arch}}")
  arch
}

is_x86_64 <- function(x) {
  x %in% c("x86_64", "x86-64")
}

is_arm64 <- function(x) {
  x %in% c("arm64")
}

installation_kind <- function() {
  cu <- cuda_version()
  if (is.null(cu)) {
    installer_message("No cuda instalation has been found. Using {.val cpu}.")
    return("cpu")
  } else if (cu == "cpu") {
    installer_message("{.envvar CUDA} is set to {.val cpu}, so using the {.val cpu}.")
    return("cpu")
  } else if (is_rocm_version(cu)) {
    installer_message("Installation kind will be {.val {cu}}.")
    return(cu)
  } else {
    cu <- paste0("cu", gsub(".", "", cu, fixed = TRUE))
    installer_message("Installation kind will be {.val {cu}}.")
    return(cu)
  }
}

# Keep these in sync with the Lantern and packaging workflow matrices.
# Upstream also publishes cu134, but we do not build Lantern for it yet.
supported_cuda_versions_windows <- c("13.2")
supported_cuda_versions_linux <- c("12.8", "12.9", "13.2")
supported_rocm_versions_linux <- c("10.0")

is_rocm_version <- function(x) {
  grepl("^rocm", x, ignore.case = FALSE)
}

check_supported_rocm_version_linux <- function(version) {
  ver <- sub("^rocm", "", version)
  if (!ver %in% supported_rocm_versions_linux) {
    cli_abort(c(
      x = "Unsupported ROCm version {.val {version}}",
      i = "Currently supported versions are: {.val {paste0('rocm', supported_rocm_versions_linux)}}."
    ))
  }
}

rocm_bundle_is_installed <- function(install_path) {
  file.exists(file.path(install_path, "lib", "libtorch_hip.so"))
}

# CUDA version detection priority:
#
# 1. TORCH_CUDATOOLKIT env var — explicit cudatoolkit R package selection.
#    Set to a version (e.g. "13.2") to force that package, or "FALSE" to
#    disable cudatoolkit detection entirely. If CUDA is also set, they must
#    agree.
#
# 2. CUDA env var — if a matching cudatoolkit R package is installed, use it.
#    If CUDA is set to "cpu", return "cpu" immediately.
#    Otherwise fall through to system CUDA.
#
# 3. Auto-detect installed cudatoolkit R packages (newest first).
#
# 4. System CUDA — CUDA_HOME / CUDA_PATH, conventional paths, nvcc on PATH.
cuda_version <- function() {
  cudatoolkit_opt <- Sys.getenv("TORCH_CUDATOOLKIT", "")
  cuda_env <- Sys.getenv("CUDA", "")

  if (!is_windows() && !is_linux()) {
    installer_message("Not on Windows or Linux. No CUDA installation supported.")
    return(NULL)
  }

  # Steps 1-3: cudatoolkit R package detection
  # Runs before CUDA=cpu so the conflict check catches CUDA + TORCH_CUDATOOLKIT.
  ver <- cuda_version_from_cudatoolkit()
  if (!is.null(ver)) return(ver)

  # If TORCH_CUDATOOLKIT was explicitly set to a version but the package
  # wasn't found, cuda_version_from_cudatoolkit() returns NULL silently.
  # Here we error for the install-time path.
  if (nzchar(cudatoolkit_opt) && tolower(cudatoolkit_opt) != "false") {
    pkg <- paste0("cuda", cudatoolkit_opt)
    cli::cli_abort(c(
      x = "R package {.pkg {pkg}} is not installed.",
      i = "Install it or unset {.envvar TORCH_CUDATOOLKIT}."
    ))
  }

  # If CUDA is set but no cudatoolkit package matched, return it directly.
  if (nzchar(cuda_env)) {
    if (cuda_env != "cpu" && !is_rocm_version(cuda_env)) {
      supported <- if (is_windows()) {
        supported_cuda_versions_windows
      } else {
        supported_cuda_versions_linux
      }
      check_supported_version(cuda_env, supported)
    } else if (is_rocm_version(cuda_env)) {
      check_supported_rocm_version_linux(cuda_env)
    }
    installer_message("{.envvar CUDA}={.val {cuda_env}} has been specified.")
    return(cuda_env)
  }

  # Step 4: System CUDA (CUDA_HOME/CUDA_PATH, conventional paths, nvcc)
  if (is_windows()) {
    return(cuda_version_from_system_windows())
  }
  cuda_ver <- cuda_version_from_system_linux()
  if (!is.null(cuda_ver)) return(cuda_ver)
  return(rocm_version_from_system_linux())
}

cuda_version_from_system_linux <- function() {
  cuda_version <- NULL
  cuda_home <- Sys.getenv("CUDA_HOME")

  if (nzchar(cuda_home)) {
    installer_message("{.envvar CUDA_HOME}={.path {cuda_home}} is specified.")
  } else {
    installer_message("{.envvar CUDA_HOME} is not specified. Looking in conventional locations.")
  }

  # This file no longer exists with cuda >= 11
  if (nzchar(cuda_home)) {
    versions_file <- file.path(cuda_home, "version.txt")
    cuda_version <- cuda_version_from_version_txt_file(versions_file)
  }

  # Query nvcc from cuda in cuda_home path.
  if (nzchar(cuda_home) && is.null(cuda_version)) {
    nvcc_path <- file.path(cuda_home, "bin", "nvcc")
    cuda_version <- nvcc_version_from_path(nvcc_path)
  }

  # Try to find in conventional location.
  if (is.null(cuda_version)) {
    versions_file <- "/usr/local/cuda/version.txt"
    cuda_version <- cuda_version_from_version_txt_file(versions_file)
  }

  # Query nvcc from conventional location
  if (is.null(cuda_version)) {
    cuda_version <- nvcc_version_from_path("/usr/local/cuda/bin/nvcc")
  }

  if (is.null(cuda_version)) {
    cuda_version <- nvcc_version_from_path("nvcc")
  }

  check_supported_version(cuda_version, supported_cuda_versions_linux)

  cuda_version
}

cuda_version_from_system_windows <- function() {
  cuda_version <- NULL
  cuda_path <- Sys.getenv("CUDA_PATH")

  if (nzchar(cuda_path)) {
    installer_message(c(
      "{.envvar CUDA_PATH}={.path {cuda_path}}.",
      "Trying to find CUDA in this path."
    ))
  } else {
    installer_message(c(
      "{.envvar CUDA_PATH} is not specified.",
      "Searching for installation in conventional locations."
    ))
  }

  if (nzchar(cuda_path)) {
    versions_file <- file.path(cuda_path, "version.txt")
    cuda_version <- cuda_version_from_version_txt_file(versions_file)
  }

  # Query nvcc from cuda in cuda_path.
  if (nzchar(cuda_path) && is.null(cuda_version)) {
    nvcc_path <- file.path(cuda_path, "bin", "nvcc.exe")
    cuda_version <- nvcc_version_from_path(nvcc_path)
  }

  if (is.null(cuda_version)) {
    installer_message("Trying to use the nvcc version that might be on your path.")
    cuda_version <- nvcc_version_from_path("nvcc")
  }

  check_supported_version(cuda_version, supported_cuda_versions_windows)

  cuda_version
}

check_supported_cuda_version_windows <- function(version) {
  check_supported_version(version, supported_cuda_versions_windows)
}

check_supported_cuda_version_linux <- function(version) {
  check_supported_version(version, supported_cuda_versions_linux)
}

rocm_version_from_system_linux <- function() {
  rocm_home <- Sys.getenv("ROCM_PATH", Sys.getenv("ROCM_HOME", "/opt/rocm"))

  version_file <- file.path(rocm_home, ".info", "version")
  if (file.exists(version_file)) {
    raw <- tryCatch(readLines(version_file, n = 1, warn = FALSE), error = function(e) NULL)
    if (!is.null(raw)) {
      ver <- sub("(\\d+\\.\\d+).*", "\\1", gsub("-.*", "", trimws(raw)))
      rocm_ver <- paste0("rocm", ver)
      installer_message("Found ROCm version {.strong {rocm_ver}} in {.path {version_file}}.")
      ok <- tryCatch({
        check_supported_rocm_version_linux(rocm_ver)
        TRUE
      }, error = function(e) FALSE)
      if (ok) return(rocm_ver)
      installer_message("ROCm version {.val {rocm_ver}} is not supported, ignoring.")
    }
  }

  installer_message("No ROCm installation found at {.path {rocm_home}}.")
  NULL
}

# Detect CUDA version from cudatoolkit R packages only (no system probing).
# Used at startup by load_cudatoolkit_libs() and as steps 1-3 in cuda_version().
# Returns a version string or NULL.
cuda_version_from_cudatoolkit <- function() {
  cudatoolkit_opt <- Sys.getenv("TORCH_CUDATOOLKIT", "")
  cuda_env <- Sys.getenv("CUDA", "")

  if (is_windows()) {
    supported <- supported_cuda_versions_windows
  } else if (is_linux()) {
    supported <- supported_cuda_versions_linux
  } else {
    return(NULL)
  }

  # TORCH_CUDATOOLKIT=FALSE disables cudatoolkit detection
  if (identical(tolower(cudatoolkit_opt), "false")) return(NULL)

  # TORCH_CUDATOOLKIT=<version> — explicit selection
  if (nzchar(cudatoolkit_opt)) {
    if (nzchar(cuda_env) && cudatoolkit_opt != cuda_env) {
      cli::cli_abort(c(
        x = "{.envvar TORCH_CUDATOOLKIT}={.val {cudatoolkit_opt}} conflicts with {.envvar CUDA}={.val {cuda_env}}.",
        i = "They must agree or only one should be set."
      ))
    }
    check_supported_version(cudatoolkit_opt, supported)
    pkg <- paste0("cuda", cudatoolkit_opt)
    if (requireNamespace(pkg, quietly = TRUE)) return(cudatoolkit_opt)
    # At startup (load_cudatoolkit_libs) we just return NULL silently.
    # cuda_version() will error separately if needed.
    return(NULL)
  }

  # CUDA=<version> — look for matching cudatoolkit package
  if (cuda_env == "cpu") return(NULL)
  if (nzchar(cuda_env)) {
    if (is_rocm_version(cuda_env)) {
      check_supported_rocm_version_linux(cuda_env)
    } else {
      check_supported_version(cuda_env, supported)
    }
    pkg <- if (is_rocm_version(cuda_env)) cuda_env else paste0("cuda", cuda_env)
    if (requireNamespace(pkg, quietly = TRUE)) return(cuda_env)
    return(NULL)
  }

  # Auto-detect installed cudatoolkit R packages (newest first)
  for (version in rev(supported)) {
    pkg <- paste0("cuda", version)
    if (requireNamespace(pkg, quietly = TRUE)) return(version)
  }

  # Auto-detect installed ROCm cudatoolkit packages (newest first)
  if (is_linux()) {
    for (version in rev(supported_rocm_versions_linux)) {
      pkg <- paste0("rocm", version)
      if (requireNamespace(pkg, quietly = TRUE)) return(paste0("rocm", version))
    }
  }

  NULL
}

check_supported_version <- function(version, supported_versions) {
  if (!is.null(version)) {
    if (!version %in% supported_versions) {
      cli_abort(c(
        x = "Unsupported CUDA version {.val {version}}",
        i = "Currently supported versions are: {.val {supported_versions}}."
      ))
    }
  }
}

is_macos <- function() {
  grepl("darwin", Sys.info()["sysname"], ignore.case = TRUE)
}

is_windows <- function() {
  grepl("windows", Sys.info()["sysname"], ignore.case = TRUE)
}

is_linux <- function() {
  grepl("linux", Sys.info()["sysname"], ignore.case = TRUE)
}

cuda_version_from_version_txt_file <- function(versions_file) {
  cuda_version <- NULL
  if (file.exists(versions_file)) {
    cuda_version <- gsub("CUDA Version |\\.[0-9]+$", "", readLines(versions_file))
    installer_message(c(
      "Found CUDA version {.strong {cuda_version}}.",
      "This version was specified in {.path {versions_file}}"
    ))
  } else {
    installer_message(c(
      "Could not find a CUDA version in {.path {versions_file}}."
    ))
  }
  cuda_version
}

nvcc_version_from_path <- function(nvcc_path) {
  suppressWarnings(
    nvcc <- tryCatch(system2(nvcc_path, "--version", stdout = TRUE, stderr = TRUE), error = function(e) NULL)
  )
  
  if (is.null(nvcc) || !any(grepl("release", nvcc))) {
    installer_message(c(
      "Tried to query nvcc from {.path {nvcc_path}}, but was unable to find a CUDA version."
    )) 
    return(NULL)
  }
  
  version <- gsub(".*release |, V.*", "", nvcc[grepl("release", nvcc)])
  installer_message(c(
    "Found CUDA version {.strong {version}}.",
    "It was found by querying nvcc at {.path {nvcc_path}}."
  ))
  
  version
}

installer_message <- function(msg) {
  if (!is_truthy(Sys.getenv("TORCH_INSTALL_DEBUG", FALSE)))
    return(invisible(msg))
  names(msg) <- rep("i", length(msg))
  cli_inform(msg, env = parent.frame(), class = "torch_install")
}

is_truthy <- function(x) {
  if (length(x) == 0) {
    return(FALSE)
  }
  
  if (length(x) > 1) {
    value_error("Unexpected value")
  }
  
  if (x == "") {
    return(FALSE)
  }
  
  if (x == "1") {
    return(TRUE)
  }
    
  (toupper(x) == TRUE)
}

lib_name <- function(name = "torch") {
  if (.Platform$OS.type == "unix") {
    paste0("lib", name, lib_ext())
  } else {
    paste0(name, lib_ext())
  }
}

lib_ext <- function() {
  if (grepl("darwin", version$os))
    ".dylib"
  else if (grepl("linux", version$os))
    ".so"
  else
    ".dll"
}

is_url <- function(x) {
  grepl("^https", x) || grepl("^http", x)
}

#' Install Torch from files
#'
#' List the Torch and Lantern libraries URLs to download as local files in order to proceed with  \code{install_torch_from_file()}.
#'
#' @inheritParams install_torch
#' @param version Not used
#' @param type Not used. This function is deprecated.
#'
#' @rdname install_torch_from_file
#' @export
get_install_libs_url <- function(version = NA, type = NA) {
  if (!is.na(type)) {
    cli_abort("Please use the env vars described in {.fn install_torch} to configure the installation type.")
  }
  if (!is.na(version)) {
    cli_abort("It's not possible to configure the libtorch version.")
  }
  out <- list(
    libtorch = libtorch_url(), 
    liblantern = lantern_url()
  )
  
  if (interactive()) {
    cli_inform(c(
      "Follow the links to download the dependencies, then set the {.envvar TORCH_URL} and {.envvar LANTERN_URL} env vars to the file paths.",
      "LibTorch: {.url {out$libtorch}}",
      "LibLantern: {.url {out$liblantern}}"
    ))
  }
  invisible(out)
}

#' Install Torch from files
#'
#' Installs Torch and its dependencies from files.
#'
#' @inheritParams install_torch
#' @param libtorch The installation archive file to use for Torch. Shall be a \code{"file://"} URL scheme.
#' @param liblantern The installation archive file to use for Lantern. Shall be a \code{"file://"} URL scheme.
#' @param ... other parameters to be passed to \code{"install_torch()"}
#'
#' @details
#'
#' When \code{"install_torch()"} initiated download is not possible, but installation archive files are
#' present on local filesystem, \code{"install_torch_from_file()"} can be used as a workaround to installation issue.
#' \code{"libtorch"} is the archive containing all torch modules, and \code{"liblantern"} is the C interface to libtorch
#' that is used for the R package. Both are highly dependent, and should be checked through \code{"get_install_libs_url()"}
#'
#' @examples
#' \dontrun{
#' # on a linux CPU platform 
#' get_install_libs_url()
#' # then after making both files available into /tmp/
#' Sys.setenv(TORCH_URL="/tmp/libtorch-v1.13.1.zip")
#' Sys.setenv(LANTERN_URL="/tmp/lantern-0.9.1.9001+cpu+arm64-Darwin.zip")
#' torch::install_torch()
#' }
#' @export
install_torch_from_file <- function(version = NA, type = NA, libtorch, liblantern, ...) {
  cli_abort(c(
    "This function is now deprecated. The same results can be achieved with {.fn install_torch}.",
    i = "Use the envvars {.envvar TORCH_URL} and {.envvar LANTERN_URL} to set the file locations."
  ))
}

download_file <- function(url, destfile) {
  withr::local_options(timeout = max(600, getOption("timeout", default = 60)))
  tryCatch({
    utils::download.file(url = url, destfile = destfile)  
  }, 
  error = function(e) {
    
    additional_messages <- c()
    if (grepl("torch-lantern-builds", url)) {
      if (!grepl("refs", url)) {
        additional_messages <- c(
          i = "If you installed from GitHub, there might be no lantern build for that commit. Try setting {.envvar TORCH_COMMIT_SHA} to {.val none} to install from the latest commit."
        )
      }
    }
    cli_abort(c(
      x = "Unable to download from {.url {url}}",
      i = "Please verify that the URL is not blocked by your firewall. See also {.url https://torch.mlverse.org/docs/articles/installation.html#file-based-download}",
      additional_messages
    ), parent = e)
  })
}

is_package_version <- function(x) {
  # .standard_regexps()$valid_numeric_version
  regex <- "([[:digit:]]+[.-])*[[:digit:]]+"
  grepl(regex, x)
}

can_write_into <- function(path) {
  file.access(path, 2 ) >= 0
}

#' Torch Installation Situation Report
#'
#' @description
#' Generate a comprehensive diagnostic report for torch installation status.
#' This function dumps everything relevant to installation and setup in one go.
#'
#' @param verbose logical; if TRUE, prints detailed information to console.
#'   Default TRUE.
#'
#' @return Invisibly returns a list containing all diagnostic information.
#'
#' @export
#' @examples
#' \dontrun{
#' install_torch_sitrep()
#' }
install_torch_sitrep <- function(verbose = TRUE) {
  # Status indicator with color
  status_msg <- function(ok, msg_ok, msg_fail = "Not available") {
    if (isTRUE(ok)) {
      if (verbose) cli::cli_alert_success(msg_ok)
      return(TRUE)
    } else {
      if (verbose) cli::cli_alert_danger(msg_fail)
      return(FALSE)
    }
  }
  # Check if a function exists (for internal functions)
  fn_exists <- function(name) {
    exists(name, envir = asNamespace("torch"), mode = "function", inherits = FALSE)
  }
  
  # Call internal function safely
  call_internal <- function(name, ...) {
    tryCatch({
      fn <- get(name, envir = asNamespace("torch"), mode = "function")
      fn(...)
    }, error = function(e) {
      if (verbose) cli::cli_alert_warning("Could not call {name}: {e$message}")
      NULL
    })
  }
  
  # Get internal variable safely
  get_internal <- function(name, default = NULL) {
    tryCatch({
      get(name, envir = asNamespace("torch"))
    }, error = function(e) default)
  }
  
  # ---- Initialize Results ----
  results <- list()
  issues <- character()
  
  # ============================================
  # Section 1: System Information
  # ============================================
  if (verbose) cli::cli_h1("System Information")
  
  # OS detection (using internal functions)
  os_type <- Sys.info()["sysname"]
  os_release <- if (os_type == "Linux") {
    tryCatch({
      if (file.exists("/etc/os-release")) {
        lines <- readLines("/etc/os-release", warn = FALSE)
        pretty_name <- grep("^PRETTY_NAME=", lines, value = TRUE)
        if (length(pretty_name) > 0) {
          gsub('^PRETTY_NAME="?([^"]+)"?$', "\\1", pretty_name)
        } else "Linux"
      } else "Linux"
    }, error = function(e) "Linux")
  } else if (os_type == "Darwin") {
    tryCatch({
      system("sw_vers -productVersion", intern = TRUE)
    }, error = function(e) "macOS")
  } else if (os_type == "Windows") {
    tryCatch({
      paste(Sys.info()["release"], Sys.info()["version"])
    }, error = function(e) "Windows")
  } else {
    as.character(os_type)
  }
  
  if (verbose) {
    cli::cli_bullets(c(
      "*" = "OS: {.val {os_type}} ({os_release})",
      "*" = "R Version: {.val {R.version.string}}",
      "*" = "Platform: {.val {R.version$platform}}",
      "*" = "Architecture: {.val {Sys.info()['machine']}}"
    ))
  }
  
  results$system <- list(
    os_type = as.character(os_type),
    os_release = os_release,
    r_version = R.version.string,
    platform = R.version$platform,
    architecture = as.character(Sys.info()["machine"])
  )
  
  # ============================================
  # Section 2: Package Information
  # ============================================
  if (verbose) cli::cli_h1("Package Information")
  
  # torch package version
  torch_pkg_version <- tryCatch({
    as.character(utils::packageVersion("torch"))
  }, error = function(e) NA_character_)
  
  # LibTorch version (from internal)
  libtorch_version <- tryCatch({
    # Try calling torch_version() if available and lantern is loaded
    if (fn_exists("torch_version")) {
      ver <- call_internal("torch_version")
      if (!is.null(ver) && !is.na(ver) && nzchar(ver)) {
        return(ver)
      }
    }
    # Fallback: read from build-version file
    install_path <- torch_install_path()
    version_file <- file.path(install_path, "build-version")
    if (file.exists(version_file)) {
      ver <- trimws(readLines(version_file, warn = FALSE, n = 1))
      if (length(ver) > 0 && nzchar(ver)) {
        return(ver)
      }
    }
    "unknown"
  }, error = function(e) "unknown")
  
  if (verbose) {
    cli::cli_bullets(c(
      "*" = "torch package: {.val {torch_pkg_version}}",
      "*" = "LibTorch: {.val {libtorch_version}}"
    ))
  }
  
  results$package <- list(
    torch_version = torch_pkg_version,
    libtorch_version = libtorch_version
  )
  
  
  # ============================================
  # Section 3: Installation Status
  # ============================================
  if (verbose) cli::cli_h1("Installation Status")
  
  # Installation path (internal function)
  install_path <- tryCatch(
    torch_install_path(),
    error = function(e) {
      issues <<- c(issues, "Cannot determine torch installation path")
      NA_character_
    }
  )
  
  if (verbose) {
    if (!is.na(install_path) && !is.null(install_path)) {
      cli::cli_alert_info("Installation path: {.path {install_path}}")
    } else {
      cli::cli_alert_warning("Installation path not found")
    }
  }
  
  # Check if torch is installed (internal function)
  # Note: torch_is_installed() checks both file existence AND loadability
  is_installed <- tryCatch(
    isTRUE(torch_is_installed()),
    error = function(e) FALSE
  )
  
  # Check individual libraries
  lantern_exists <- FALSE  # Initialize to ensure it's always defined
  torch_libs <- FALSE

  if (!is.na(install_path) && !is.null(install_path)) {

    # Lantern library - check using consistent method with torch libs
    lantern_exists <- tryCatch({
      # Check in standard locations
      lib_dirs <- file.path(install_path, c("lib", "lib64", "bin"))
      lib_dirs <- lib_dirs[dir.exists(lib_dirs)]

      found <- FALSE
      for (ld in lib_dirs) {
        if (file.exists(file.path(ld, lib_name("lantern")))) {
          found <- TRUE
          break
        }
      }
      found
    }, error = function(e) FALSE)

    # LibTorch libraries
    torch_libs <- tryCatch({
      lib_dirs <- file.path(install_path, c("lib", "lib64", "bin"))
      lib_dirs <- lib_dirs[dir.exists(lib_dirs)]

      found <- FALSE
      for (ld in lib_dirs) {
        libs <- list.files(ld, pattern = "^libtorch\\.|^torch\\.", recursive = TRUE)
        if (length(libs) > 0) {
          found <- TRUE
          break
        }
      }
      found
    }, error = function(e) FALSE)
  }

  # Now show installation status based on file existence
  if (verbose) {
    if (lantern_exists && torch_libs) {
      cli::cli_alert_success("Torch installation files found")
    } else if (lantern_exists || torch_libs) {
      cli::cli_alert_warning("Incomplete torch installation (some files missing)")
    } else {
      cli::cli_alert_danger("Torch installation files NOT found - run `install_torch()`")
    }
  }

  # Report individual library status
  if (verbose) {
    status_msg(
      lantern_exists,
      "Lantern library found",
      "Lantern library NOT found"
    )

    status_msg(
      torch_libs,
      "LibTorch libraries found",
      "LibTorch libraries NOT found"
    )
  }

  # Add issues based on file existence vs loadability
  if (!lantern_exists && !torch_libs) {
    issues <<- c(issues, "Torch installation files not found. Run `install_torch()`")
  } else if (!lantern_exists) {
    issues <<- c(issues, "Lantern library missing")
  } else if (!torch_libs) {
    issues <<- c(issues, "LibTorch libraries missing")
  } else if (lantern_exists && torch_libs && !is_installed) {
    # Files exist but torch_is_installed() verification failed
    issues <<- c(issues, "Torch libraries found but cannot be loaded (verification failed)")
  }

  # Note: LibTorch version "unknown" is only a problem if torch isn't working
  # If lantern loads successfully later, unknown version is just missing metadata

  # List actual library files in verbose mode
  if (verbose && !is.na(install_path) && !is.null(install_path)) {
    lib_dirs <- file.path(install_path, c("lib", "lib64", "bin"))
    lib_dirs <- lib_dirs[dir.exists(lib_dirs)]
    if (length(lib_dirs) > 0) {
      cli::cli_text("\n{.strong Library files:}")
      for (ld in lib_dirs) {
        files <- list.files(ld, pattern = "\\.(so|dylib|dll)$", full.names = FALSE)
        if (length(files) > 0) {
          cli::cli_ul(files)
        }
      }
    }
  }
  
  results$installation <- list(
    install_path = install_path,
    is_installed = is_installed
  )
  
  # ============================================
  # Section 4: Lantern Loading Status
  # ============================================
  if (verbose) cli::cli_h1("Lantern Loading Status")

  # Check lantern_started global state
  lantern_started <- tryCatch({
    globals_env <- get(".globals", envir = asNamespace("torch"))
    isTRUE(globals_env$lantern_started)
  }, error = function(e) FALSE)

  status_msg(
    lantern_started,
    "Lantern is loaded and initialized",
    "Lantern is NOT loaded"
  )

  # Handle contradictory states
  if (!lantern_exists && lantern_started) {
    if (verbose) {
      cli::cli_alert_info(
        "Note: Lantern library file not found in standard locations, but Lantern is loaded and functional"
      )
    }
  }

  # Add issue if Lantern library exists but is not loaded
  if (lantern_exists && !lantern_started) {
    issues <<- c(issues, "Lantern library file exists but is not loaded")
  }

  results$lantern <- list(
    is_loaded = lantern_started,
    file_found = lantern_exists
  )

  # ============================================
  # Section 4b: Library Dependencies Check (Linux only)
  # ============================================
  if (os_type == "Linux" && lantern_exists && !is.na(install_path) && !is.null(install_path)) {
    if (verbose) cli::cli_h1("Library Dependencies")

    # Find liblantern.so path
    lantern_path <- NULL
    lib_dirs <- file.path(install_path, c("lib", "lib64", "bin"))
    lib_dirs <- lib_dirs[dir.exists(lib_dirs)]

    for (ld in lib_dirs) {
      candidate <- file.path(ld, lib_name("lantern"))
      if (file.exists(candidate)) {
        lantern_path <- candidate
        break
      }
    }

    if (!is.null(lantern_path)) {
      # Run ldd to check dependencies
      ldd_output <- tryCatch({
        system2("ldd", lantern_path, stdout = TRUE, stderr = TRUE)
      }, error = function(e) NULL)

      if (!is.null(ldd_output)) {
        # Parse ldd output for missing libraries
        missing_libs <- grep("=> not found", ldd_output, value = TRUE)

        if (length(missing_libs) > 0) {
          # Extract library names
          missing_lib_names <- gsub("^\\s*([^=]+)\\s*=>.*", "\\1", missing_libs)
          missing_lib_names <- trimws(missing_lib_names)

          if (verbose) {
            cli::cli_alert_danger("Missing library dependencies detected:")
            for (lib in missing_lib_names) {
              cli::cli_bullets(c("x" = "{.file {lib}}"))
            }
          }

          # Add to issues
          issues <<- c(issues,
            paste0("Missing library dependencies for liblantern.so: ",
                   paste(missing_lib_names, collapse = ", ")),
            "These libraries must be available in LD_LIBRARY_PATH or system paths"
          )

          # Special handling for common CUDA library issues
          if (any(grepl("libcudart", missing_lib_names))) {
            issues <<- c(issues,
              "Missing libcudart.so.12: Ensure CUDA runtime libraries are in LD_LIBRARY_PATH",
              "You may need to add the CUDA lib directory (e.g., /usr/local/cuda/lib64) to LD_LIBRARY_PATH"
            )
          }

          results$library_dependencies <- list(
            checked = TRUE,
            missing = missing_lib_names
          )
        } else {
          if (verbose) {
            cli::cli_alert_success("All library dependencies are satisfied")
          }
          results$library_dependencies <- list(
            checked = TRUE,
            missing = character(0)
          )
        }

        # Optionally show all dependencies in verbose mode
        if (verbose && length(ldd_output) > 0) {
          cli::cli_text("\n{.strong All dependencies for liblantern.so:}")
          for (line in ldd_output) {
            # Highlight "not found" lines
            if (grepl("not found", line)) {
              cli::cli_text("  {.emph {line}}")
            } else {
              cli::cli_text("  {line}")
            }
          }
        }
      } else {
        if (verbose) {
          cli::cli_alert_warning("Could not run ldd to check library dependencies")
        }
        results$library_dependencies <- list(
          checked = FALSE,
          error = "ldd command failed"
        )
      }
    } else {
      if (verbose) {
        cli::cli_alert_info("Skipping ldd check: liblantern.so path not found")
      }
      results$library_dependencies <- list(
        checked = FALSE,
        reason = "liblantern.so not found"
      )
    }
  } else if (os_type == "Darwin" && lantern_exists && !is.na(install_path) && !is.null(install_path)) {
    # macOS: use otool -L instead
    if (verbose) cli::cli_h1("Library Dependencies")

    # Find liblantern.dylib path
    lantern_path <- NULL
    lib_dirs <- file.path(install_path, c("lib", "lib64", "bin"))
    lib_dirs <- lib_dirs[dir.exists(lib_dirs)]

    for (ld in lib_dirs) {
      candidate <- file.path(ld, lib_name("lantern"))
      if (file.exists(candidate)) {
        lantern_path <- candidate
        break
      }
    }

    if (!is.null(lantern_path)) {
      otool_output <- tryCatch({
        system2("otool", c("-L", lantern_path), stdout = TRUE, stderr = TRUE)
      }, error = function(e) NULL)

      if (!is.null(otool_output)) {
        # Check for any paths that don't exist
        # This is a simplified check - could be enhanced
        if (verbose) {
          cli::cli_alert_success("Library dependency check available via otool")
          cli::cli_text("\n{.strong Dependencies for liblantern.dylib:}")
          for (line in otool_output) {
            cli::cli_text("  {line}")
          }
        }
        results$library_dependencies <- list(
          checked = TRUE,
          tool = "otool"
        )
      }
    }
  }

  # ============================================
  # Section 5: CUDA Status
  # ============================================
  if (verbose) cli::cli_h1("CUDA Status")
  
  # Detected CUDA version (for installation)
  detected_cuda <- tryCatch({
    if (fn_exists("cuda_version")) {
      call_internal("cuda_version")
    } else {
      NULL
    }
  }, error = function(e) NULL)
  
  # Installation kind
  install_kind <- tryCatch({
    if (fn_exists("installation_kind")) {
      call_internal("installation_kind")
    } else {
      "unknown"
    }
  }, error = function(e) "unknown")
  
  if (verbose) {
    cli::cli_alert_info("Installation type: {.val {install_kind}}")
    if (!is.null(detected_cuda)) {
      label <- if (is_rocm_version(detected_cuda)) "Detected ROCm version" else "Detected CUDA version"
      cli::cli_alert_info("{label}: {.val {detected_cuda}}")
    }
  }

  # Check if detected CUDA version is supported
  # Reuses check_supported_cuda_version_* functions from installation
  if (!is.null(detected_cuda) && !is_rocm_version(detected_cuda) && (is_linux() || is_windows())) {
    cuda_supported <- tryCatch({
      if (is_windows()) {
        check_supported_cuda_version_windows(detected_cuda)
        TRUE
      } else if (is_linux()) {
        check_supported_cuda_version_linux(detected_cuda)
        TRUE
      }
    }, error = function(e) {
      # Extract error message which contains supported versions
      list(supported = FALSE, message = conditionMessage(e))
    })

    if (is.list(cuda_supported) && !cuda_supported$supported) {
      if (verbose) {
        cli::cli_alert_warning(
          "Detected CUDA {.val {detected_cuda}} is not officially supported"
        )
        # Parse supported versions from error message
        cli::cli_alert_info("{cuda_supported$message}")
      }

      issues <<- c(issues,
        paste0("Detected CUDA version ", detected_cuda, " is not supported"),
        "torch may not work correctly. Consider using a supported CUDA version or CPU build through {.cmd Sys.setenv(CUDA='cpu')}."
      )
    } else if (verbose) {
      cli::cli_alert_success("Detected CUDA version is supported")
    }
  }

  # CUDA availability (requires loaded lantern)
  cuda_available <- tryCatch({
    if (isTRUE(lantern_started)) {
      isTRUE(torch::cuda_is_available())
    } else {
      FALSE
    }
  }, error = function(e) FALSE)
  
  status_msg(
    cuda_available,
    "CUDA is available",
    "CUDA is NOT available (or Lantern not loaded)"
  )
  
  cuda_info <- list(
    install_kind = install_kind,
    detected_version = detected_cuda,
    is_available = cuda_available
  )
  
  # Detailed CUDA info if available
  if (isTRUE(cuda_available)) {
    
    # Device count
    device_count <- tryCatch({
      torch::cuda_device_count()
    }, error = function(e) NA_integer_)
    
    if (verbose) {
      cli::cli_alert_info("GPU device count: {.val {device_count}}")
    }
    cuda_info$device_count <- device_count
    
    # Runtime version
    runtime_version <- tryCatch({
      torch::cuda_runtime_version()
    }, error = function(e) NA)
    
    if (verbose && !is.na(runtime_version)) {
      cli::cli_alert_info("CUDA runtime version: {.val {runtime_version}}")
    }
    cuda_info$runtime_version <- as.character(runtime_version)
    
    # Current device
    if (!is.na(device_count) && device_count > 0) {
      current_device <- tryCatch({
        torch::cuda_current_device()
      }, error = function(e) NA_integer_)
      
      if (verbose && !is.na(current_device)) {
        cli::cli_alert_info("Current device: {.val {current_device}}")
      }
      cuda_info$current_device <- current_device
      
      # Device capability
      capability <- tryCatch({
        torch::cuda_get_device_capability(current_device)
      }, error = function(e) NULL)
      
      if (!is.null(capability)) {
        if (verbose) {
          cli::cli_alert_info("Device capability: {.val {capability['Major']}}.{.val {capability['Minor']}}")
        }
        cuda_info$capability <- capability
      }
      
      # Memory stats
      memory_stats <- tryCatch({
        torch::cuda_memory_stats(current_device)
      }, error = function(e) NULL)

      if (!is.null(memory_stats)) {
        if (verbose) {
          # Extract peak allocated memory using correct structure
          alloc <- tryCatch({
            # cuda_memory_stats returns allocated_bytes$all$peak
            peak_bytes <- memory_stats$allocated_bytes$all$peak
            if (!is.null(peak_bytes) && is.numeric(peak_bytes) && length(peak_bytes) > 0) {
              round(peak_bytes / 1024^3, 2)
            } else {
              0
            }
          }, error = function(e) 0)
          cli::cli_alert_info("Peak GPU memory: {.val {alloc}} GB")
        }
        cuda_info$memory <- memory_stats
      }
    }
  }
  
  results$cuda <- cuda_info

  # ============================================
  # Section 5b: ROCm / HIP Status
  # ============================================
  if (is_rocm_version(install_kind %||% "")) {
    if (verbose) cli::cli_h1("ROCm / HIP Status")
    if (verbose) cli::cli_alert_info("ROCm build: {.val {install_kind}}")

    hip_found <- !is.na(install_path) && !is.null(install_path) &&
      rocm_bundle_is_installed(install_path)

    status_msg(
      hip_found,
      "libtorch_hip.so found (ROCm/HIP bundle)",
      "libtorch_hip.so NOT found — install the ROCm libtorch kit"
    )

    if (!hip_found) {
      issues <<- c(issues,
        "ROCm build selected but libtorch_hip.so is missing.",
        "Run make_rocm_kit.sh --install or set TORCH_URL to the ROCm libtorch archive."
      )
    }

    results$rocm <- list(install_kind = install_kind, hip_lib_found = hip_found)
  }

  # ============================================
  # Section 6: Backend Status
  # ============================================
  if (verbose) cli::cli_h1("Backend Status")
  
  backends <- list()
  
  # cuDNN
  cudnn_avail <- tryCatch({
    if (isTRUE(lantern_started)) isTRUE(torch::backends_cudnn_is_available()) else FALSE
  }, error = function(e) FALSE)
  
  status_msg(
    cudnn_avail,
    "cuDNN is available",
    "cuDNN is NOT available"
  )
  backends$cudnn <- cudnn_avail
  
  if (isTRUE(cudnn_avail)) {
    cudnn_ver <- tryCatch({
      torch::backends_cudnn_version()
    }, error = function(e) NA)
    if (verbose && !is.na(cudnn_ver)) {
      cli::cli_alert_info("cuDNN version: {.val {cudnn_ver}}")
    }
    backends$cudnn_version <- as.character(cudnn_ver)
  }
  
  # MKL
  mkl_avail <- tryCatch({
    if (isTRUE(lantern_started)) isTRUE(torch::backends_mkl_is_available()) else FALSE
  }, error = function(e) FALSE)
  
  status_msg(
    mkl_avail,
    "MKL is available",
    "MKL is NOT available"
  )
  backends$mkl <- mkl_avail
  
  # MKL-DNN
  mkldnn_avail <- tryCatch({
    if (isTRUE(lantern_started)) isTRUE(torch::backends_mkldnn_is_available()) else FALSE
  }, error = function(e) FALSE)
  
  status_msg(
    mkldnn_avail,
    "MKL-DNN is available",
    "MKL-DNN is NOT available"
  )
  backends$mkldnn <- mkldnn_avail
  
  # OpenMP
  openmp_avail <- tryCatch({
    if (isTRUE(lantern_started)) isTRUE(torch::backends_openmp_is_available()) else FALSE
  }, error = function(e) FALSE)
  
  status_msg(
    openmp_avail,
    "OpenMP is available",
    "OpenMP is NOT available"
  )
  backends$openmp <- openmp_avail
  
  # MPS (Apple Silicon)
  mps_avail <- tryCatch({
    if (isTRUE(lantern_started)) isTRUE(torch::backends_mps_is_available()) else FALSE
  }, error = function(e) FALSE)
  
  if (os_type == "Darwin") {
    status_msg(
      mps_avail,
      "MPS (Apple Silicon GPU) is available",
      "MPS is NOT available"
    )
  }
  backends$mps <- mps_avail
  
  results$backends <- backends
  
  # ============================================
  # Section 7: Environment Variables
  # ============================================
  if (verbose) cli::cli_h1("Environment Variables")
  
  # List of relevant torch/CUDA environment variables
  torch_env_vars <- c(
    "TORCH_HOME", "TORCH_URL", "LANTERN_URL", "LANTERN_BASE_URL",
    "TORCH_INSTALL", "TORCH_LOAD", "TORCH_INSTALL_DEBUG", "TORCH_LOG",
    "TORCH_VERIFY_LOAD", "CUDA", "CUDA_HOME", "CUDA_PATH",
    "CUDA_VISIBLE_DEVICES", "LD_LIBRARY_PATH", "DYLD_LIBRARY_PATH"
  )
  
  env_values <- list()
  
  for (var in torch_env_vars) {
    val <- Sys.getenv(var, unset = NA_character_)
    if (!is.na(val)) {
      env_values[[var]] <- val
      if (verbose) {
        cli::cli_bullets(c("*" = "{.envvar {var}}: {.val {val}}"))
      }
    }
  }
  
  if (length(env_values) == 0 && verbose) {
    cli::cli_alert_info("No torch-related environment variables set")
  }
  
  results$env_vars <- env_values
  
  # ============================================
  # Section 8: Issues and Recommendations
  # ============================================
  if (verbose) cli::cli_h1("Issues and Recommendations")
  
  # Issue: Lantern library exists but not loaded
  # (Already noted in Installation Status, but provide OS-specific guidance here)
  if (lantern_exists && !lantern_started) {
    if (isTRUE(os_type == "Linux")) {
      issues <<- c(issues,
        "Troubleshooting: Check shared library dependencies with:",
        "  ldd <install_path>/lib/liblantern.so",
        "  Look for 'not found' errors indicating missing system libraries."
      )
    } else if (isTRUE(os_type == "Darwin")) {
      issues <<- c(issues,
        "Troubleshooting: Check library dependencies with:",
        "  otool -L <install_path>/lib/liblantern.dylib"
      )
    } else if (isTRUE(os_type == "Windows")) {
      issues <<- c(issues,
        "Troubleshooting: Ensure Visual C++ Redistributable is installed.",
        "  Download from: https://aka.ms/vs/17/release/vc_redist.x64.exe"
      )
    }
  }
  
  # Issue: CUDA version mismatch (not applicable to ROCm builds)
  if (isTRUE(cuda_available) && !is.null(detected_cuda) && !is_rocm_version(detected_cuda)) {
    runtime_ver <- cuda_info$runtime_version
    if (!is.null(runtime_ver) && !is.na(runtime_ver) && 
        is.character(detected_cuda) && is.character(runtime_ver)) {
      if (detected_cuda != gsub("\\.", "", runtime_ver)) {
        issues <<- c(issues,
          paste0("CUDA version mismatch: detected ", detected_cuda, 
                 " but runtime reports ", runtime_ver)
        )
      }
    }
  }
  
  # Issue: CUDA expected but not available
  if (isTRUE(lantern_started) && 
      is.character(install_kind) && 
      !is.na(install_kind) &&
      install_kind != "cpu" && 
      !isTRUE(cuda_available)) {
    issues <<- c(issues,
      "CUDA build installed but CUDA not available.",
      "  Check CUDA installation and driver.",
      "  Verify CUDA_VISIBLE_DEVICES is not hiding all GPUs."
    )
  }
  
  # Print issues
  if (length(issues) > 0) {
    if (verbose) {
      for (issue in issues) {
        cli::cli_alert_warning(issue)
      }
    }
  } else {
    if (verbose) cli::cli_alert_success("No issues detected")
  }
  
  results$issues <- issues
  
  # ============================================
  # Return Results
  # ============================================
  invisible(results)
}
