context("scalar")

test_that("double scalar", {
  expect_true(is_torch_scalar(torch_scalar(1)))
})

test_that("int scalar", {
  expect_true(is_torch_scalar(torch_scalar(1L)))
})

test_that("bool scalar", {
  expect_true(is_torch_scalar(torch_scalar(TRUE)))
})

test_that("primitive scalar arguments agree with explicit scalar objects", {
  x <- torch_tensor(c(-2, 0, 2))
  values <- list(2L, -1.25, TRUE, FALSE, -0, Inf, -Inf, NaN, NA_real_, NA_integer_, NA)

  for (value in values) {
    explicit <- torch_scalar(value)
    expect_equal_to_tensor(torch_add(x, value), torch_add(x, explicit))
    expect_equal_to_tensor(torch_mul(x, value), torch_mul(x, explicit))
  }
})

test_that("multiple scalar arguments remain independent", {
  x <- torch_tensor(c(1, 2))
  expect_equal_to_r(torch_add(x, 2L, alpha = 3L), c(7, 8))
  expect_equal_to_r(torch_add(x, c(3, 4)), c(4, 6))
  expect_equal_to_r(torch_add(x, structure(2, class = "custom_scalar")), c(3, 4))
  expect_equal_to_r(torch_add(x, 2, alpha = torch_scalar(0.5)), c(2, 3))
  expect_equal_to_r(torch_add(x, 2, alpha = torch_tensor(3)), c(7, 8))
  expect_equal_to_r(torch_div(x, 2, rounding_mode = "floor"), c(0, 1))
})

test_that("optional and indexed scalar arguments preserve their behavior", {
  x <- torch_tensor(c(-2, 0, 2))
  expect_equal_to_r(torch_clamp(x, min = -0.25, max = 0.75), c(-0.25, 0, 0.75))
  expect_equal_to_tensor(torch_clamp(x, min = 0), torch_clamp(x, min = torch_scalar(0)))
  x[1] <- 0.25
  expect_equal_to_r(x, c(0.25, 0, 2))

  expect_error(x$fill_("bad"))
  x$fill_(1.5)
  expect_equal_to_r(x, rep(1.5, 3))
})
