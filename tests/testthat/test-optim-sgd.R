context("optim-sgd")

test_that("optim_sgd works", {
  expect_optim_works(optim_sgd, list(lr = 0.1))
  expect_optim_works(optim_sgd, list(lr = 0.1, momentum = 0.1))
  expect_optim_works(optim_sgd, list(lr = 0.1, momentum = 0.1, nesterov = TRUE))
  expect_optim_works(optim_sgd, list(lr = 0.1, weight_decay = 0.1))
  expect_optim_works(optim_sgd, list(lr = 0.1, momentum = 0.1, dampening = 0.2))
})

test_that("optim have classes", {

  expect_equal(
    class(optim_sgd),
    c("optim_sgd", "torch_optimizer_generator")
  )

  opt <- optim_sgd(lr = 0.1, list(torch_tensor(1, requires_grad = TRUE)))
  expect_equal(
    class(opt),
    c("optim_sgd", "torch_optimizer", "R6")
  )

  expect_true(is_optimizer(opt))

})

test_that("copy state between optimizers corecctly", {

  # start with a tensor and make one step in the optimize
  x <- torch_tensor(1, requires_grad = TRUE)

  opt <- optim_adam(x, lr = 0.1)
  (2*x)$backward()
  opt$step()
  opt$zero_grad()

  # now copy that tensor and its optimizer and make a step
  with_no_grad({
    y <- torch_empty(1, requires_grad = TRUE)$copy_(x)
  })
  opt2 <- optim_adam(y, lr = 1) # use a different LR to make sure it is recovered
  opt2$load_state_dict(opt$state_dict())
  expect_equal(opt2$param_groups[[1]]$lr, 0.1)

  (2*y)$backward()
  opt2$step()
  opt2$state_dict()

  # another step in the original optimizer
  (2*x)$backward()
  opt$step()
  opt$zero_grad()

  expect_equal_to_tensor(x, y)
})

test_that("zero_grad set_to_none", {
  # start with a tensor and make one step in the optimize
  x <- torch_tensor(1, requires_grad = TRUE)

  opt <- optim_sgd(x, lr = 0.1)
  (2*x)$backward()
  opt$step()
  opt$zero_grad(set_to_none = TRUE)

  expect_true(is_undefined_tensor(x$grad))
})

test_that("optimizers skip parameters without gradients", {
  for (optimizer in list(optim_sgd, optim_adam)) {
    x <- torch_tensor(1, requires_grad = TRUE)
    y <- torch_tensor(2, requires_grad = TRUE)
    opt <- optimizer(list(x, y), lr = 0.1)

    (2 * x)$backward()
    opt$step()
    expect_lt(as.numeric(x), 1)
    expect_equal(as.numeric(y), 2)

    opt$zero_grad(set_to_none = TRUE)
    before <- as.numeric(x)
    opt$step()
    expect_equal(as.numeric(x), before)
    expect_equal(as.numeric(y), 2)
  }
})

test_that("SGD reuses momentum across steps", {
  for (nesterov in c(FALSE, TRUE)) {
    x <- torch_tensor(1, requires_grad = TRUE)
    opt <- optim_sgd(x, lr = 0.1, momentum = 0.9, nesterov = nesterov)
    x$grad <- torch_tensor(1)
    opt$step()
    opt$step()

    expected <- if (nesterov) 0.539 else 0.71
    expect_equal(as.numeric(x), expected, tolerance = 1e-6)
    saved <- opt$state_dict()$state[["1"]]
    expect_equal(as.numeric(saved$momentum_buffer), 1.9, tolerance = 1e-6)
  }
})

test_that("plain SGD reads current gradients and rates in parameter order", {
  for (device in c("cpu", if (cuda_is_available()) "cuda")) {
    x <- nn_parameter(torch_tensor(3, device = device))
    y <- torch_tensor(5, device = device, requires_grad = TRUE)
    opt <- optim_sgd(list(list(params = list(x, x)), list(params = list(y), lr = 0.5)), lr = 0.25)
    x$grad <- torch_tensor(2, device = device)
    alias <- x
    expect_null(opt$step())
    expect_equal(as.numeric(alias), 2)
    expect_equal(as.numeric(y), 5)
    opt$param_groups[[1]]$lr <- 0.5
    x$grad <- torch_tensor(1, device = device)
    y$grad <- torch_tensor(4, device = device)
    with_no_grad({
      opt$step()
      expect_false(cpp_autograd_is_enabled())
    })
    expect_equal(as.numeric(x), 1)
    expect_equal(as.numeric(y), 3)
    expect_equal(as.numeric(x$grad), 1)
    expect_true(x$requires_grad)
    expect_length(opt$state_dict()$state, 0)
  }
})

test_that("plain SGD restores gradient mode after ordered update errors", {
  x <- torch_tensor(1, requires_grad = TRUE)
  y <- torch_ones(1, requires_grad = TRUE)
  opt <- optim_sgd(list(x, y), lr = 0.5)
  x$grad <- torch_tensor(1)
  y$grad <- torch_ones(2)
  expect_error(opt$step(), "broadcast|shape|size")
  expect_true(cpp_autograd_is_enabled())
  expect_equal(as.numeric(x), 0.5)
})

test_that("SGD honors replaced tensor methods", {
  x <- torch_tensor(1, requires_grad = TRUE)
  x$grad <- torch_tensor(1)
  opt <- optim_sgd(x, lr = 0.5)
  previous <- Tensor$methods$add_
  on.exit(Tensor$methods$add_ <- previous)
  Tensor$set("public", "add_", function(...) stop("custom update"))
  expect_error(opt$step(), "custom update")
})
