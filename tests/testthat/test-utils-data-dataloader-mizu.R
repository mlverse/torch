skip_if_not_installed("mizu", "0.1.1.9000")

mizu_iter <- function(...) {
  withr::local_options(torch.dataloader_use_mizu = TRUE)
  batch_iter(...)
}

mizu_pids <- function(iter) {
  vapply(
    iter$.__enclos_env__$private$channels,
    function(ch) as.integer(mizu::mizu_channel_info(ch)$peer_pid),
    integer(1)
  )
}

test_that("batches arrive in sampler order, then the iterator is exhausted", {
  iter <- mizu_iter(
    function(i) {
      Sys.sleep(if (i %% 2 == 1) 0.05 else 0)
      torch_tensor(i)
    },
    n = 7,
    num_workers = 3
  )
  out <- vapply(1:7, function(i) dataloader_next(iter)$item(), numeric(1))
  expect_equal(out, 1:7)
  expect_null(dataloader_next(iter))
  expect_null(dataloader_next(iter))
})

test_that("a dataset can have tensors in its enclosing environment", {
  unused <- torch_ones(3)
  iter <- mizu_iter(function(i) torch_zeros(2))
  expect_equal_to_tensor(dataloader_next(iter), torch_zeros(2))
})

test_that("a worker survives a batch that fails", {
  iter <- mizu_iter(function(i) {
    if (i == 1) stop("batch 3321")
    if (i == 2) return(structure(list(1), extra = torch_ones(1)))
    torch_tensor(i)
  })
  expect_error(dataloader_next(iter), class = "runtime_error", "3321")
  # mizu cannot send a tensor in an attribute
  expect_error(dataloader_next(iter), class = "runtime_error", "attribute")
  expect_equal(dataloader_next(iter)$item(), 3)
})

test_that("a batch that timed out can be waited for again", {
  iter <- mizu_iter(
    function(i) {
      if (i == 1) Sys.sleep(1)
      torch_tensor(i)
    },
    timeout = 50
  )
  expect_error(dataloader_next(iter), class = "runtime_error", "timed out")
  Sys.sleep(1.5)
  expect_equal(dataloader_next(iter)$item(), 1)
  expect_equal(dataloader_next(iter)$item(), 2)
})

test_that("a worker that dies is an error", {
  iter <- mizu_iter(function(i) quit(status = 3), timeout = 20000)
  expect_error(dataloader_next(iter), class = "runtime_error", "exited")
})

test_that("a worker that cannot reply is an error, not the end of the data", {
  iter <- mizu_iter(function(i) {
    if (i == 2) {
      ns <- baseenv()
      unlockBinding("serialize", ns)
      assign("serialize", function(...) stop("no reply 4410"), ns)
      stop("batch")
    }
    torch_tensor(i)
  })
  expect_equal(dataloader_next(iter)$item(), 1)
  expect_error(dataloader_next(iter), class = "runtime_error", "4410")
})

test_that("a worker loads its next batch while the current one is in use", {
  dir <- withr::local_tempdir()
  iter <- mizu_iter(function(i) {
    file.create(file.path(dir, i))
    torch_tensor(i)
  })
  dataloader_next(iter)
  deadline <- Sys.time() + 10
  while (!file.exists(file.path(dir, 2)) && Sys.time() < deadline) Sys.sleep(0.05)
  expect_true(file.exists(file.path(dir, 2)))
  expect_false(file.exists(file.path(dir, 3)))
})

test_that("values kept from a batch do not keep its shared memory", {
  iter <- mizu_iter(function(i) {
    list(
      x = torch_ones(1e6),
      label = 1:32 + 0L,
      nested = list(name = letters, class = factor(letters))
    )
  })
  batch <- dataloader_next(iter)
  region <- function(x) .Call(mizu:::mizu_zc_view_name, x)
  expect_null(region(batch$label))
  expect_null(region(batch$nested$name))
  expect_null(region(batch$nested$class))
  expect_identical(batch$label, 1:32)
  expect_identical(batch$nested, list(name = letters, class = factor(letters)))
})

test_that("a tensor larger than the channel arena crosses", {
  iter <- mizu_iter(function(i) torch_arange(1, 2e6, dtype = torch_float64()))
  for (i in 1:3) {
    x <- dataloader_next(iter)
    expect_equal(x$sum()$item(), sum(as.numeric(1:2e6)))
  }
})

test_that("a batch that cannot be sent names the opt-out", {
  iter <- mizu_iter(function(i) if (i == 1) nn_linear(1, 1) else torch_tensor(i))
  expect_error(
    dataloader_next(iter),
    class = "runtime_error",
    "torch.dataloader_use_mizu = FALSE"
  )
  expect_equal(dataloader_next(iter)$item(), 2)
})

test_that("a worker that cannot start names the opt-out", {
  expect_error(
    mizu_iter(function(i) i, worker_init_fn = function(id) quit(status = 3)),
    class = "runtime_error",
    "exited.*torch.dataloader_use_mizu = FALSE"
  )
  local_mocked_bindings(
    mizu_channel = function(...) stop("no space 7751"),
    .package = "mizu"
  )
  expect_error(
    mizu_iter(function(i) i),
    class = "runtime_error",
    "torch.dataloader_use_mizu = FALSE.*7751"
  )
})

test_that("standard output of the workers is discarded", {
  script <- withr::local_tempfile(fileext = ".R")
  writeLines(
    c(
      "library(torch)",
      "options(torch.dataloader_use_mizu = TRUE)",
      "ds <- dataset(",
      "  initialize = function() {},",
      "  .getitem = function(i) { cat('worker output'); torch_tensor(i) },",
      "  .length = function() 1",
      ")",
      "iter <- dataloader_make_iter(dataloader(ds(), num_workers = 1))",
      "cat('value', dataloader_next(iter)$item())"
    ),
    script
  )
  out <- callr::rscript(script, show = FALSE, stderr = NULL)$stdout
  expect_match(out, "value 1")
  expect_no_match(out, "worker output")
})

test_that("workers exit and shared memory is released", {
  skip_on_os("windows")
  drop_iter <- function(iter, use) {
    pids <- mizu_pids(iter)
    use(iter)
    rm(iter)
    pids
  }
  slow <- function(i) {
    if (i == 1) Sys.sleep(1)
    torch_ones(1e6)
  }
  pids <- c(
    drop_iter(mizu_iter(function(i) torch_ones(1e6), num_workers = 2), dataloader_next),
    drop_iter(
      mizu_iter(slow, timeout = 50),
      function(iter) expect_error(dataloader_next(iter), "timed out")
    ),
    drop_iter(
      mizu_iter(function(i) quit(status = 3)),
      function(iter) expect_error(dataloader_next(iter), "exited")
    )
  )
  gc()
  gc()
  expect_exited(pids)

  skip_on_os("mac")
  regions <- function() {
    pattern <- paste0("mizu.*", format(as.hexmode(Sys.getpid())), "_")
    list.files("/dev/shm", pattern)
  }
  expect_identical(regions(), character())
})
