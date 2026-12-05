# LibTorch removed named tensors in 2.13. Keep these R entry points so existing
# code receives an explanation instead of an error about a missing native symbol.
named_tensors_removed <- function() {
  runtime_error(paste0(
    "Named tensors are no longer supported: LibTorch removed them in version 2.13. ",
    "Use integer dimension indices and omit dimension names."
  ))
}

check_no_dimension_names <- function(names) {
  if (!is.null(names)) {
    named_tensors_removed()
  }
  invisible(NULL)
}

torch_dimname <- function(name) {
  named_tensors_removed()
}

torch_dimname_list <- function(names) {
  named_tensors_removed()
}

is_torch_dimname <- function(x) {
  inherits(x, "torch_dimname")
}

is_torch_dimname_list <- function(x) {
  inherits(x, "torch_dimname_list")
}

#' @export
as.character.torch_dimname_list <- function(x, ...) {
  named_tensors_removed()
}

#' @export
as.character.torch_dimname <- function(x, ...) {
  named_tensors_removed()
}
