test_that("jit compile works", {
  comp <- jit_compile("
  def fn (x):
    return torch.abs(x)

  def foo (x):
    return torch.sum(x)

  ")

  expect_equal_to_tensor(
    comp$fn(torch_tensor(-1)),
    torch_tensor(1)
  )
  expect_equal_to_tensor(
    comp$foo(torch_tensor(c(1, 2, 3))),
    torch_tensor(c(1, 2, 3))$sum()
  )
})

test_that("compiled functions match names and keep omitted defaults", {
  cu <- jit_compile("
  def f(a: Tensor, b: Tensor, scale: int = 10, offset: int = 0):
    return a * scale + b + offset
  ")
  a <- torch_tensor(1)
  b <- torch_tensor(2)
  expect_equal_to_tensor(cu$f(b = b, a = a), cu$f(a, b))
  expect_equal_to_tensor(cu$f(a, b, offset = jit_scalar(1L)), cu$f(a, b) + 1)
  expect_error(cu$f(a, typo = b), "typo")
})

test_that("function are alive even if compilation unit dies", {
  comp <- jit_compile("
  def fn (x):
    return torch.abs(x)

  def foo (x):
    return torch.sum(x)

  ")

  fn <- comp$fn
  rm(comp)
  expect_error(
    {
      gc()
      gc() # this shouldn't trigger a delete on `comp` because `fn` is protecting it.
    },
    regexp = NA
  )

  expect_equal_to_tensor(
    fn(torch_tensor(-1)),
    torch_tensor(1)
  )

  rm(fn)
  expect_error(gc(), regexp = NA)
})
