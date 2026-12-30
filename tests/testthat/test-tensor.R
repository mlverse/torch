context("tensor")

test_that("Can create a tensor", {
  x <- torch_tensor(1)
  expect_s3_class(x, "torch_tensor")

  x <- torch_tensor(1, dtype = torch_double())
  expect_s3_class(x, "torch_tensor")

  x <- torch_tensor(numeric(), dtype = torch_float32())
  expect_equal(dim(x), 0)

  x <- torch_tensor(1)
  expect_true(x$dtype == torch_float32())

  x <- torch_tensor(1, dtype = torch_double())
  expect_true(x$dtype == torch_double())

  device <- x$device
  expect_equal(device$type, "cpu")
})

test_that("Numeric tensors", {
  x <- c(1, 2, 3, 4)
  expect_equal_to_r(torch_tensor(x), x)

  x <- matrix(c(1, 2, 3, 4), ncol = 2)
  expect_equal_to_r(torch_tensor(x), x)

  x <- array(c(1, 2, 3, 4, 5, 6, 7, 8), dim = c(2, 2, 2))
  expect_equal_to_r(torch_tensor(x), x)

  x <- c(NaN, -Inf, Inf)
  expect_equal_to_r(torch_tensor(x), x)
})

test_that("Integer tensors", {
  x <- 1:4
  expect_equal_to_r(torch_tensor(x)$to(dtype = torch_int()), x)

  x <- matrix(c(1:4), ncol = 2)
  expect_equal_to_r(torch_tensor(x)$to(dtype = torch_int()), x)

  x <- array(c(1:8), dim = c(2, 2, 2))
  expect_equal_to_r(torch_tensor(x)$to(dtype = torch_int()), x)

  x <- 1:5
  expect_equal_to_r(torch_tensor(1:5), x)

  x <- matrix(c(1:4), ncol = 2)
  expect_equal_to_r(torch_tensor(x), x)

  x <- array(c(1:8), dim = c(2, 2, 2))
  expect_equal_to_r(torch_tensor(x), x)

  x <- 1:5
  expect_equal_to_r(torch_tensor(bit64::as.integer64(x)), x)

  x <- array(c(1:8), dim = c(2, 2, 2))
  o <- as.integer64(torch_tensor(x))
  expect_s3_class(o, "integer64")
  expect_s3_class(o, "array")
  expect_equal(dim(o), dim(x))

  x <- as.integer64(.Machine$integer.max) * 2
  y <- torch_tensor(x)
  z <- as.integer64(y)

  expect_equal(as.integer64(z), x)

  x <- torch_tensor(.Machine$integer.max)
  expect_equal(as.integer(x), .Machine$integer.max)
  expect_warning(as_array(2L * x))
  expect_warning(as.integer(2L * x))
})

test_that("Logical tensors", {
  x <- c(TRUE, TRUE, FALSE, FALSE)
  expect_equal_to_r(torch_tensor(x), x)

  x <- matrix(c(TRUE, TRUE, FALSE, FALSE), ncol = 2)
  expect_equal_to_r(torch_tensor(x), x)

  x <- array(c(rep(TRUE, 4), rep(FALSE, 4)), dim = c(2, 2, 2))
  expect_equal_to_r(torch_tensor(x), x)
})

test_that("Cuda tensor convertion", {
  skip_if_cuda_not_available()

  x <- torch_tensor(1, device = torch_device("cuda"))
  expect_error(as_array(x), regexp = NA)

  x <- x$to(dtype = torch_float(), device = torch_device("cpu"))
  expect_equal_to_r(x, 1)
})

test_that("Pass only device argument to `to`", {
  x <- torch_tensor(1)
  expect_tensor(x$to(dtype = torch_int()))
  expect_tensor(x$to(device = torch_device("cpu")))
  expect_tensor(x$to(device = torch_device("cpu"), dtype = torch_int()))

  y <- torch_tensor(1, dtype = torch_long())
  k <- x$to(other = y)
  expect_true(k$dtype == torch_long())
})

test_that("cuda and cpu methods", {
  skip_if_cuda_not_available()

  x <- torch_tensor(1)
  y <- x$cuda()

  expect_true(y$device$type == "cuda")

  # calling twice dont error
  y$cuda()
  expect_true(y$device$type == "cuda")

  k <- y$cpu()

  expect_true(k$device$type == "cpu")
})

test_that("stride", {
  x <- torch_randn(10, 10)
  expect_identical(x$stride(), c(10, 1))
  expect_identical(x$stride(1), 10)
  expect_identical(x$stride(2), 1)
})

test_that("is_contiguous", {
  x <- torch_randn(10, 10)
  expect_true(x$is_contiguous())
  x$t_()
  expect_true(!x$is_contiguous())
})

test_that("is_cuda", {
  x <- torch_randn(10, 10)
  expect_true(!x$is_cuda)

  skip_if_cuda_not_available()

  x <- torch_randn(10, 10, device = torch_device("cuda"))
  expect_true(x$is_cuda)
})

test_that("ndim", {
  x <- torch_randn(10, 10)
  expect_identical(x$ndim, x$dim())
  expect_equal(x$ndim, 2)
})

test_that("as.matrix", {
  x <- torch_randn(2, 2)
  r <- as.matrix(x)
  expect_true("matrix" %in% class(r))
  expect_equal(dim(r), c(2, 2))

  x <- torch_randn(2, 2, 2)
  r <- as.matrix(x)
  expect_true("matrix" %in% class(r))
  expect_equal(dim(r), c(8, 1))
})

test_that("print tensor is truncated", {
  local_edition(3)
  expect_snapshot_output(torch_arange(0, 99))
  expect_snapshot_output(torch_arange(0, 24))
  expect_snapshot_output(print(torch_arange(0, 99), n = 50))
  expect_snapshot_output(print(torch_arange(0, 99), n = -1))
})

test_that("scatter works", {
  index <- torch_tensor(matrix(c(1, 2), ncol = 1), dtype = torch_long())

  z <- torch_zeros(3, 5)
  expected_out <- torch_zeros(3, 5)
  expected_out[1:2, 1] <- 1L

  expect_equal_to_tensor(z$scatter(1, index, 1), expected_out)
  expect_equal_to_tensor(z$scatter_(1, index, 1), expected_out)
})

test_that("unnamed tensor queries remain available", {
  x <- torch_randn(2, 2)
  expect_false(x$has_names())
  expect_null(x$names)
})

test_that("rename reports removal of named tensors", {
  x <- torch_randn(2, 2)
  expect_error(
    x$rename("W", "H"),
    "Named tensors are no longer supported",
    class = "runtime_error"
  )
  expect_error(
    x$rename_(W = "a"),
    "Named tensors are no longer supported",
    class = "runtime_error"
  )
  expect_tensor_shape(x, c(2, 2))
  expect_false(x$has_names())
})

test_that("is_leaf", {
  a <- torch_rand(10, requires_grad = TRUE)
  expect_true(a$is_leaf)

  skip_if_cuda_not_available()
  a <- 2 * torch_rand(10, requires_grad = TRUE)$to(device = "cuda")
  expect_true(!a$is_leaf)
})

test_that("max and min", {
  x <- torch_tensor(1:10)

  expect_equal_to_r(x$min(), 1L)
  expect_equal_to_r(x$max(), 10L)

  expect_equal_to_r(x$min(other = 9L)[10], 9L)
  expect_equal_to_r(x$max(other = 2L)[1], 2L)

  x <- torch_tensor(
    rbind(
      c(1, 5, 0),
      c(2, 7, 9),
      c(5, 1, 4)
    )
  )
  expect_equal_to_r(x$min(dim = 2)[[1]], c(0, 2, 1))
  expect_equal_to_r(x$min(dim = 2)[[2]], c(3L, 1L, 2L))
  expect_tensor_shape(x$min(dim = 2, keepdim = TRUE)[[2]], c(3L, 1L))

  expect_equal_to_r(x$max(dim = 2)[[1]], c(5, 9, 5))
  expect_equal_to_r(x$max(dim = 2)[[2]], c(2L, 3L, 1L))
  expect_tensor_shape(x$min(dim = 2, keepdim = TRUE)[[2]], c(3L, 1L))

  expect_error(
    x$min(dim = 1, other = 2),
    class = "value_error"
  )


  x <- torch_tensor(c(1, 2))
  expect_equal_to_r(x$min(other = c(2, 1)), c(1, 1))
  expect_equal_to_r(x$max(other = c(2, 1)), c(2, 2))
})

test_that("element_size works", {
  x <- torch_tensor(1, dtype = torch_int8())
  result <- x$element_size()
  expect_equal(result, 1L)
  types <- list(
    torch_float32(),
    torch_float(),
    torch_float64(),
    torch_double(),
    torch_float16(),
    torch_half(),
    torch_uint8(),
    torch_int8(),
    torch_int16(),
    torch_short(),
    torch_int32(),
    torch_int(),
    torch_int64(),
    torch_long(),
    torch_bool(),
    torch_quint8(),
    torch_qint8(),
    torch_qint32()
  )
  for (type in types) {
    if (type == torch_quint8() || type == torch_qint8() || type == torch_qint32()) {
      x <- torch_tensor(1, dtype = torch_float())
      x <- torch_quantize_per_tensor(x, scale = 0.1, zero_point = 10, dtype = type)
    } else {
      x <- torch_tensor(1, dtype = type)
    }

    result <- x$element_size()
    expect_true(is.integer(result))
    expect_true(result > 0L)
    expect_true(length(result) == 1)
  }
})

test_that("tensor$bool works", {
  x <- torch_tensor(c(1, 0, 1))
  result <- x$bool()
  expected <- x$to(torch_bool())
  expect_equal_to_tensor(result, expected)

  expect_silent(
    result <- x$bool(memory_format = torch_contiguous_format())
  )
  expect_equal_to_tensor(result, expected)
})

test_that("copy_ respects the origin requires_grad", {
  x <- torch_randn(1, requires_grad = FALSE)
  y <- torch_randn(1, requires_grad = TRUE)

  x$copy_(y)
  expect_true(x$requires_grad)

  x <- torch_randn(1, requires_grad = FALSE)
  with_no_grad({
    x$copy_(y)
  })
  expect_false(x$requires_grad)

  x <- torch_randn(1, requires_grad = TRUE)
  y <- torch_randn(1, requires_grad = FALSE)
  expect_error(x$copy_(y))

  x <- torch_randn(1, requires_grad = TRUE)
  with_no_grad({
    x$copy_(y)
  })
  expect_true(x$requires_grad)

  x <- torch_randn(1, requires_grad = TRUE)
  y <- torch_randn(1, requires_grad = TRUE)
  with_no_grad({
    x$copy_(y)
  })
  expect_true(x$requires_grad)
})

test_that("size works", {
  x <- torch_randn(1, 2, 3, 4, 5)

  expect_equal(x$size(1), 1)
  expect_equal(x$size(-1), 5)
  expect_equal(x$size(-2), 4)
  expect_equal(x$size(4), 4)

  expect_error(x$size(0))
})

test_that("tensor identity works as expected", {
  skip_on_os("mac")

  v <- runif(1)
  gctorture()
  x <- torch_tensor(v)
  y <- x$abs_()$abs_()
  z <- x$abs_()
  gctorture(FALSE)

  expect_equal(rlang::obj_address(x), rlang::obj_address(y))
  expect_equal(rlang::obj_address(x), rlang::obj_address(z))

  rm(x)
  gc()

  class(y) <- class(torch_tensor(1))
  expect_equal_to_r(y, v, tolerance = 1e-7)

  x <- y$abs_()

  expect_equal(rlang::obj_address(x), rlang::obj_address(y))
})

test_that("tensor wrappers share classes without sharing mutations", {
  x <- torch_ones(2)
  y <- torch_zeros(2)
  expected_class <- c("torch_tensor", "R7")

  class(x)[1] <- "custom_tensor"
  expect_identical(class(y), expected_class)
  expect_identical(class(torch_ones(1)), expected_class)

  class(x) <- expected_class
  expect_identical(x, x$add_(1))
  expect_equal_to_r(x, c(2, 2))
})

test_that("collected wrappers can be recreated for saved native tensors", {
  saved <- NULL
  capture <- autograd_function(
    forward = function(ctx, input) {
      ctx$save_for_backward(input)
      input * 2
    },
    backward = function(ctx, grad_output) {
      saved <<- ctx$saved_variables[[1]]
      list(input = 2 * grad_output)
    }
  )
  input <- torch_tensor(3, requires_grad = TRUE)
  output <- capture(input)
  rm(input)
  gc()

  output$backward()
  expect_equal_to_r(saved, 3)
  with_no_grad({
    expect_identical(saved, saved$abs_())
  })
})

test_that("explicit release clears identity while a saved native tensor survives", {
  saved <- NULL
  capture <- autograd_function(
    forward = function(ctx, input) {
      ctx$save_for_backward(input)
      input * 2
    },
    backward = function(ctx, grad_output) {
      saved <<- ctx$saved_variables[[1]]
      list(input = 2 * grad_output)
    }
  )
  input <- torch_tensor(3, requires_grad = TRUE)
  old_address <- rlang::obj_address(input)
  output <- capture(input)
  torch_tensor_free(input)

  expect_no_error(output$backward())
  expect_equal_to_r(saved, 3)
  expect_false(identical(rlang::obj_address(saved), old_address))
  with_no_grad({
    expect_identical(saved, saved$abs_())
  })
})

test_that("print tensors with grad_fn and requires_grad", {
  x <- torch_tensor(c(1, 2, 3))
  y <- torch_tensor(c(1, 2, 3), requires_grad = TRUE)
  z <- torch_log(y)

  testthat::local_edition(3)
  expect_snapshot({
    print(x)
    print(y)
    print(z)
  })
})

test_that("using with optim", {
  skip_on_os("mac")

  expect_error(regexp = NA, {
    x <- torch_tensor(100, requires_grad = TRUE)
    opt <- optim_adam(x, lr = 1)
    l <- (2 * x^2)$mean()
    l$backward()
    gctorture(TRUE)
    opt$step()
    gctorture(FALSE)
  })
})

test_that("can create tensors from tensors", {
  x <- torch_tensor(1)
  y <- torch_tensor(x)
  expect_false(rlang::obj_address(x) == rlang::obj_address(y))
  expect_equal_to_tensor(x, y)
})

test_that("print complex tensors", {
  testthat::local_edition(3)
  skip_on_os("windows")
  skip_on_os("linux")
  x <- torch_complex(torch_randn(10), torch_randn(10))
  expect_snapshot(
    print(x)
  )

  x$requires_grad_(TRUE)
  expect_snapshot(
    print(x)
  )

  y <- 2*x
  expect_snapshot(
    print(y)
  )
})

test_that("complex tensors modifications and acessing", {

  real <- torch_randn(10, 10)
  imag <- torch_randn(10, 10)
  x <- torch_complex(real, imag)

  expect_equal_to_tensor(x$real, real)
  expect_equal_to_tensor(x$imag, imag)

  real <- torch_randn(10, 10)
  imag <- torch_randn(10, 10)
  x$real <- real
  x$imag <- imag

  expect_equal_to_tensor(x$real, real)
  expect_equal_to_tensor(x$imag, imag)

})

test_that("create complex from and to R", {

  x <- complex(real = c(0, 1), imaginary = c(1, 1))
  y <- torch_tensor(x)

  expect_equal_to_r(y$imag, Im(x))
  expect_equal_to_r(y$real, Re(x))
  expect_true(y$dtype == torch_cfloat())

  x <- complex(real = runif(1), imaginary = runif(1))
  y <- torch_tensor(x, dtype = torch_cdouble())

  expect_equal_to_r(y$imag, Im(x))
  expect_equal_to_r(y$real, Re(x))
  expect_true(y$dtype == torch_cdouble())

  x <- torch_complex(torch_randn(10, 10), torch_randn(10, 10))
  y <- as.array(x)
  z <- torch_tensor(y)

  expect_true(torch_allclose(x, z))

  x <- torch_complex(1, 1)
  y <- as.array(x)
  z <- torch_tensor(y)
  expect_true(torch_allclose(x, z))
  expect_equal(as.complex(x), complex(real = 1,imaginary = 1))

})

test_that("expand works", {
  x <- torch_tensor(1)
  y <- x$expand(c(1, 2, 3))
  expect_equal(y$size(), c(1, 2, 3))
  y <- x$expand(c(2, 2, 3), TRUE)
  expect_equal(y$size(), c(2, 2, 3))
  y <- x$expand(c(2, 2, 3), FALSE)
  expect_equal(y$size(), c(2, 2, 3))
})

test_that("narrow_copy works", {
  x <- torch_tensor(1:10)
  y <- torch_narrow_copy(x, dim = 1, start = 1, length = 3)
  expect_equal(y$size(), c(3))
  expect_equal(y, torch_tensor(2:4))
})

test_that("is_sparse works", {
  x <- torch_randn(5, 5)
  expect_false(x$is_sparse())
  x <- torch_sparse_coo_tensor(rbind(sample(10), sample(10)), rnorm(10))
  expect_true(x$is_sparse())
})

test_that("indices() returns one based indices for sparse tensors", {
  idx <- torch_tensor(
    matrix(c(1, 2, 2, 3, 1, 3), ncol = 3, byrow = TRUE),
    dtype = torch_int64()
  )
  values <- torch_tensor(c(3, 4, 5), dtype = torch_float32())
  sparse <- torch_sparse_coo_tensor(idx, values, size = c(3, 3))$coalesce()

  expect_equal_to_tensor(sparse$indices(), idx)
})

test_that("as_array errors for sparse tensors", {
  idx <- torch_tensor(
    matrix(c(1, 2, 2, 3), nrow = 2),
    dtype = torch_int64()
  )
  values <- torch_tensor(c(3, 4), dtype = torch_float32())
  sparse <- torch_sparse_coo_tensor(idx, values, size = c(3, 3))

  expect_error(
    as_array(sparse),
    "Sparse tensors are not supported for as_array conversion.",
    fixed = TRUE
  )
})

test_that("CSR sparse tensors can be printed", {
  x <- torch_randn(3, 3)$to_sparse_csr()
  expect_output(print(x), "torch_tensor")
})

test_that("is_sparse_csr works", {
  x <- torch_randn(3, 3)
  expect_false(x$is_sparse_csr())

  csr <- x$to_sparse_csr()
  expect_true(csr$is_sparse_csr())

  coo <- torch_sparse_coo_tensor(
    torch_tensor(matrix(c(1, 2), nrow = 2), dtype = torch_long()),
    torch_tensor(1, dtype = torch_float()),
    size = c(3, 3)
  )
  expect_false(coo$is_sparse_csr())
})

test_that("to_sparse converts CSR back to COO", {
  x <- torch_eye(3)
  csr <- x$to_sparse_csr()
  coo <- csr$to_sparse()

  expect_true(coo$is_sparse())
  expect_false(coo$is_sparse_csr())
  expect_equal_to_tensor(coo$to_dense(), x)
})

test_that("to_sparse with sparse_dim works", {
  x <- torch_randn(3, 3)
  sparse <- x$to_sparse(sparse_dim = 2L)
  expect_true(sparse$is_sparse())
  expect_equal_to_tensor(sparse$to_dense(), x)
})

test_that("to_sparse with dense_dim works", {
  x <- torch_randn(3, 4, 5)
  # dense_dim=1 means the last dim stays dense, sparse_dim = 3 - 1 = 2
  sparse <- x$to_sparse(dense_dim = 1L)
  expect_true(sparse$is_sparse())
  expect_equal_to_tensor(sparse$to_dense(), x)

  # dense_dim=0 is equivalent to full sparse (sparse_dim = ndim)
  sparse0 <- x$to_sparse(dense_dim = 0L)
  expect_true(sparse0$is_sparse())
  expect_equal_to_tensor(sparse0$to_dense(), x)
})

test_that("as_array errors for CSR sparse tensors", {
  x <- torch_randn(3, 3)$to_sparse_csr()
  expect_error(
    as_array(x),
    "Sparse tensors are not supported for as_array conversion.",
    fixed = TRUE
  )
})

test_that("can make a byte tensor from a raw vector", {

  x <- charToRaw("hello world")
  ten <- torch_tensor(x)

  expect_equal(ten$dtype$.type(), "Byte")
  expect_equal(length(x), length(ten))

  expect_equal(as.array(ten), x)
  expect_equal(rawToChar(as.array(ten)), "hello world")
})

test_that("to can change both device and dtype", {

  x <- torch_randn(10, 10)
  y <- x$to(dtype = "double", device = "meta")

  expect_true(y$dtype == torch_double())
  expect_true(y$device == torch_device("meta"))
})

test_that("can convert to half using the method `half()`", {
  x <- torch_randn(10, 10)
  y <- x$half()

  expect_true(y$dtype == torch_half())

  x <- torch_tensor(1, dtype="half")
  expect_equal(as.numeric(x), 1)
})

test_that("can create tensor from a buffer", {
  x <- runif(10)
  y <- torch_tensor_from_buffer(x, shape = 10, dtype = "float64")
  expect_equal(as.numeric(y), x)
  y$add_(1)
  expect_equal(as.numeric(y), x)
})

test_that("tensors derived from a blob keep its memory alive", {
  local_blob_lib()
  blob <- blob_call("blob_new", as.numeric(1:12))
  x <- torch_tensor_from_blob(
    blob[[1]], blob[[2]], blob[[3]],
    shape = c(3, 4), dtype = "float64"
  )
  expect_true(blob_call("blob_is_null", blob[[2]]))
  expect_equal(as.matrix(x), matrix(1:12, nrow = 3, byrow = TRUE))

  row <- x[2, ]
  transposed <- row$view(c(2, 2))$t()
  released <- blob_released()
  rm(x, row)
  expect_equal(blob_released(), released)
  expect_equal(as.matrix(transposed), matrix(5:8, nrow = 2))

  rm(transposed)
  expect_equal(blob_released(), released + 1L)
  rm(blob)
  expect_equal(blob_released(), released + 1L)
})

test_that("a blob can be released outside of the R thread", {
  local_blob_lib()
  blob <- blob_call("blob_new", c(1, 2, 3))
  x <- torch_tensor_from_blob(
    blob[[1]], blob[[2]], blob[[3]],
    shape = 3, dtype = "float64"
  )
  blob_call("blob_hold", x)
  released <- blob_released()
  rm(x)
  expect_equal(blob_released(), released)
  expect_true(blob_call("blob_drop_in_thread"))
  expect_equal(blob_released(), released + 1L)
})

test_that("a blob can have strides", {
  local_blob_lib()
  blob <- blob_call("blob_new", as.numeric(1:6))
  x <- torch_tensor_from_blob(
    blob[[1]], blob[[2]], blob[[3]],
    shape = c(2, 3), dtype = "float64", strides = c(1, 2)
  )
  expect_equal(as.matrix(x), matrix(1:6, nrow = 2))
  x$add_(1)
  expect_equal(as.matrix(x), matrix(2:7, nrow = 2))
})

test_that("empty and zero-dimensional blobs are released", {
  local_blob_lib()
  numel <- function(shape) {
    blob <- blob_call("blob_new", 1)
    x <- torch_tensor_from_blob(
      blob[[1]], blob[[2]], blob[[3]],
      shape = shape, dtype = "float64"
    )
    x$numel()
  }
  released <- blob_released()
  expect_equal(numel(integer()), 1)
  expect_equal(numel(c(0, 3)), 0)
  expect_equal(blob_released(), released + 2L)
})

test_that("a blob is on the CPU whatever the current device is", {
  local_blob_lib()
  blob <- blob_call("blob_new", 1)
  with_device(device = "meta", {
    x <- torch_tensor_from_blob(
      blob[[1]], blob[[2]], blob[[3]],
      shape = 1, dtype = "float64"
    )
  })
  expect_equal(x$device$type, "cpu")
})

test_that("the caller keeps a blob when the tensor can't be created", {
  testthat::local_edition(3)
  local_blob_lib()
  blob <- blob_call("blob_new", 1)
  null <- blob_call("blob_null")
  released <- blob_released()
  from_blob <- function(data = blob[[1]], context = blob[[2]],
                        deleter = blob[[3]], shape = 1, ...) {
    torch_tensor_from_blob(data, context, deleter, shape, dtype = "float64", ...)
  }

  expect_snapshot(from_blob(shape = -1), error = TRUE)
  expect_snapshot(from_blob(shape = 1.5), error = TRUE)
  expect_snapshot(from_blob(strides = c(1, 1)), error = TRUE)
  expect_snapshot(from_blob(data = 1), error = TRUE)
  expect_snapshot(from_blob(data = null), error = TRUE)
  expect_snapshot(from_blob(context = null), error = TRUE)
  expect_snapshot(from_blob(deleter = null), error = TRUE)
  expect_snapshot(
    from_blob(shape = c(2^40, 2^40)),
    error = TRUE,
    transform = function(lines) lines[1:2]
  )
  expect_false(blob_call("blob_is_null", blob[[2]]))
  expect_equal(blob_released(), released)

  x <- from_blob()
  expect_snapshot(from_blob(), error = TRUE)
  expect_equal(as.numeric(x), 1)
})

test_that("can create a buffer from a tensor", {
  x <- torch_randn(10, 10)
  y <- buffer_from_torch_tensor(x)
  z <- torch_tensor_from_buffer(y, shape = c(10, 10), dtype="float")
  expect_true(torch_allclose(x, z))
})

test_that("can copy a mps tensor", {
  skip_if_not_m1_mac()
  x <- array(runif(100), dim = c(10, 10))
  y <- torch_tensor(x, device="mps")
  x_ <- as.array(y)

  expect_true(all.equal(x, x_, tolerance = 1e-5))
})

test_that("cloning works and preserves attributes", {
  # buffer
  x_buf <- nn_buffer(torch_tensor(1))
  x_buf_clone <- x_buf$clone()
  expect_equal(attributes(x_buf), attributes(x_buf_clone))
  x_buf[1] <- 2
  expect_false(torch_equal(x_buf, x_buf_clone))

  # parameter
  x_param <- nn_parameter(torch_tensor(1))
  x_param_clone <- x_param$clone()
  expect_equal(attributes(x_param), attributes(x_param_clone))
  x_param$requires_grad_(FALSE) # otherwise we cannot modify tensor in-place
  x_param[1] <- 2
  expect_false(torch_equal(x_param, x_param_clone))

  # tensor
  x <- torch_tensor(1)
  x_clone <- x$clone()
  expect_equal(attributes(x_clone), attributes(x))
  x[1] <- 2
  expect_false(torch_equal(x_clone, x))
})

test_that("requires grad is left unchanged when cloning tensor", {
  x_requires_grad = torch_tensor(1, requires_grad = TRUE)
  x_no_requires_grad <- torch_tensor(1, requires_grad = FALSE)
  expect_true(x_requires_grad$clone()$requires_grad)
  expect_false(x_no_requires_grad$clone()$requires_grad)
})

test_that("grad_fn and cloning", {
  # this is the same behaviour as shown by PyTorch's .clone() method
  x <- torch_tensor(1, requires_grad = TRUE)
  x1 <- x$clone()
  expect_true(grepl(pattern = "CloneBackward0", capture.output(x1$grad_fn), fixed = TRUE))
})

test_that("cuda tensor can be converted to tensor", {
  skip_if_cuda_not_available()
  x <- as.array(torch_tensor(1, device = "cuda"))
  expect_equal(x, 1)
})

test_that("detach preserves attributes (#1136)", {
  x <- nn_parameter(torch_tensor(1)$requires_grad_(TRUE))
  expect_true(inherits(x$detach(), "nn_parameter"))
})

test_that("head and tail works", {
  x <- torch_tensor(1:10)
  expect_equal_to_r(head(x), 1:6)
  expect_equal_to_r(tail(x), 5:10)

  x <- torch_stack(list(x, x), dim = 2)
  expect_equal_to_r(head(x, n = 3), cbind(1:3, 1:3))
  expect_equal_to_r(tail(x, n = 4), cbind(7:10, 7:10))

  # sparse
  i <- torch_tensor(matrix(c(1,2,2,3), nrow=2), dtype=torch_int64())
  v <- torch_tensor(c(3,4), dtype=torch_float32())
  x <- torch_sparse_coo_tensor(i, v, size = c(3,3))

  expect_equal_to_r(head(x, 2)$to_dense(), head(as.matrix(x$to_dense()), 2))
  expect_true(torch_allclose(tail(x, 2)$to_dense(), tail(x$to_dense(), 2)))
})

test_that("tensor metadata inspection does not initialize or modify R's RNG", {
  withr::local_preserve_seed()
  tensors <- list(torch_tensor(1), torch_ones(2, 3), torch_empty(0, 3))

  inspect <- function(x) {
    list(x$shape, x$dim(), x$numel(), x$element_size(), x$device, x$dtype)
  }
  if (exists(".Random.seed", envir = .GlobalEnv, inherits = FALSE)) {
    rm(".Random.seed", envir = .GlobalEnv)
  }
  invisible(lapply(tensors, inspect))
  seed_created <- exists(".Random.seed", envir = .GlobalEnv, inherits = FALSE)

  set.seed(123)
  seed_before <- .Random.seed
  invisible(lapply(tensors, inspect))
  seed_after <- .Random.seed

  expect_false(seed_created)
  expect_identical(seed_after, seed_before)
})
