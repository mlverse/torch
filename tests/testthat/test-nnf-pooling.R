test_that("1d pooling", {
  pools <- list(
    nnf_max_pool1d,
    nnf_avg_pool1d
  )

  x <- torch_randn(100, 10, 5)
  for (p in pools) {
    e <- p(x, kernel_size = 3)
    expect_tensor_shape(e, c(100, 10, 1))

    e <- p(x, kernel_size = 3, stride = 2)
    expect_tensor_shape(e, c(100, 10, 2))
  }

  e <- nnf_lp_pool1d(x, norm_type = 2, kernel_size = 3)
  expect_tensor_shape(e, c(100, 10, 1))

  e <- nnf_adaptive_avg_pool1d(x, output_size = 1)
  expect_tensor_shape(e, c(100, 10, 1))

  e <- nnf_adaptive_max_pool1d(x, output_size = 1)
  expect_tensor_shape(e, c(100, 10, 1))
})

test_that("2d pooling", {
  pools <- list(
    nnf_max_pool2d,
    nnf_avg_pool2d
  )

  x <- torch_randn(100, 10, 5, 5)
  for (p in pools) {
    e <- p(x, kernel_size = 3)
    expect_tensor_shape(e, c(100, 10, 1, 1))

    e <- p(x, kernel_size = 3, stride = 2)
    expect_tensor_shape(e, c(100, 10, 2, 2))
  }

  e <- nnf_lp_pool2d(x, norm_type = 2, kernel_size = 3)
  expect_tensor_shape(e, c(100, 10, 1, 1))

  e <- nnf_adaptive_avg_pool2d(x, output_size = c(1, 1))
  expect_tensor_shape(e, c(100, 10, 1, 1))

  e <- nnf_adaptive_max_pool2d(x, output_size = c(1, 1))
  expect_tensor_shape(e, c(100, 10, 1, 1))
})

test_that("adaptive average pooling preserves every CUDA batch element (#1524)", {
  skip_if_cuda_not_available()

  values <- c(1, -2, 3, -4, 5)
  for (case in list(
    list(pool = nnf_adaptive_avg_pool1d, shape = c(5, 1, 1), output = 2),
    list(pool = nnf_adaptive_avg_pool3d, shape = c(5, 1, 1, 1, 1), output = c(2, 1, 1))
  )) {
    data <- array(values, dim = case$shape)
    expected <- case$pool(torch_tensor(data), case$output)
    x <- torch_tensor(data, device = "cuda")
    expect_equal_to_tensor(case$pool(x, case$output)$cpu(), expected)

    # Singleton dimensions may have arbitrary strides even on contiguous tensors.
    x <- x$as_strided(case$shape, c(1, rep(5, length(case$shape) - 1)))
    expect_true(x$is_contiguous())
    expect_equal_to_tensor(case$pool(x, case$output)$cpu(), expected)
  }
})
