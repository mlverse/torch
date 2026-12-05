context("dimname-list")

test_that("dimname entry points explain removal of named tensors", {
  expect_error(
    torch_dimname("hello"),
    "LibTorch removed them in version 2.13",
    class = "runtime_error"
  )
  expect_error(
    torch_dimname_list(c("hello", "world")),
    "LibTorch removed them in version 2.13",
    class = "runtime_error"
  )
})
