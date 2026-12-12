test_that("native sequential execution matches eager forwards and gradients", {
  skip_if(getRversion() < "4.2.0")
  for (device in c("cpu", if (cuda_is_available()) "cuda")) {
    layers <- list(
      nn_conv2d(2, 4, 3, padding = 1, groups = 2),
      nn_relu(), nn_max_pool2d(2, ceil_mode = TRUE),
      nn_adaptive_avg_pool2d(c(2, 2)), nn_flatten(), nn_linear(16, 3)
    )
    model <- do.call(nn_sequential, layers)
    model$to(device = device)
    x <- torch_randn(3, 2, 7, 7, device = device, requires_grad = TRUE)
    expected <- x
    for (layer in layers) expected <- layer(expected)
    expected$sum()$backward()
    dx <- x$grad$clone()
    grads <- lapply(model$parameters, function(p) p$grad$clone())
    model$zero_grad()
    x$grad$zero_()

    actual <- cpp_nn_sequential(layers, function() x, .sequential_methods)
    expect_tensor(actual)
    expect_equal_to_tensor(actual, expected)
    actual$sum()$backward()
    expect_equal_to_tensor(x$grad, dx)
    for (i in seq_along(grads)) {
      expect_equal_to_tensor(model$parameters[[i]]$grad, grads[[i]])
    }
  }
})

test_that("sequential reads live parameters and options after construction", {
  layer <- nn_linear(2, 2)
  model <- nn_sequential(layer, nn_relu())
  x <- torch_ones(1, 2)
  model(x)
  layer$weight <- nn_parameter(torch_zeros(2, 2))
  layer$bias <- nn_parameter(torch_ones(2))
  expect_equal_to_tensor(model(x), x)
  pool <- nn_max_pool2d(2)
  model <- nn_sequential(nn_relu(), pool)
  x <- torch_randn(1, 2, 4, 4)
  expect_equal_to_tensor(model(x), pool(torch_relu(x)))
  pool$return_indices <- TRUE
  expect_equal_to_tensor(model(x)[[2]], pool(torch_relu(x))[[2]])
})

test_that("sequential fallback preserves R methods and lazy inputs", {
  custom <- nn_module("nn_relu", forward = function(input) input + 3)
  x <- torch_tensor(-1)
  expect_equal(as.numeric(nn_sequential(custom(), nn_relu())(x)), 2)
  ignore <- nn_module(forward = function(input) torch_tensor(2))
  model <- nn_sequential(ignore(), nn_relu())
  expect_equal(as.numeric(model(stop("unused input"))), 2)

  layers <- list(nn_relu(inplace = TRUE), nn_relu())
  expect_null(cpp_nn_sequential(layers, function() x, .sequential_methods))
  expect_equal(as.numeric(x), -1)
  expect_equal(as.numeric(do.call(nn_sequential, layers)(x)), 0)
  expect_equal(as.numeric(x), 0)
})
