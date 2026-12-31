# Runs a test once for each transport that a multi-worker dataloader can use.
test_transports <- function(desc, code) {
  code <- substitute(code)
  env <- parent.frame()
  for (transport in c("mizu", "serialized")) {
    eval(
      bquote(test_that(.(paste0(desc, " (", transport, ")")), {
        local_transport(.(transport))
        .(code)
      })),
      env
    )
  }
}

local_transport <- function(transport, env = parent.frame()) {
  if (transport == "mizu") {
    skip_if_not_installed("mizu", "0.1.1.9000")
  }
  withr::local_options(
    torch.dataloader_use_mizu = transport == "mizu",
    .local_envir = env
  )
}

test_transports("dataloader works with num_workers", {
  if (cuda_is_available()) {
    skip_on_os("windows")
  }

  ds <- dataset(
    .length = function() {
      20
    },
    initialize = function() {},
    .getitem = function(id) {
      list(x = .worker_info$id)
    }
  )

  dl <- dataloader(ds(), batch_size = 10, num_workers = 2)
  it <- dataloader_make_iter(dl)
  i <- 1
  expect_warning(class = "deprecated", {
    for (batch in enumerate(dl)) {
      expect_equal_to_tensor(batch$x, i * torch_ones(10))
      i <- i + 1
    }
  })
})

test_transports("dataloader catches errors on workers", {
  if (cuda_is_available()) {
    skip_on_os("windows")
  }

  ds <- dataset(
    .length = function() {
      20
    },
    initialize = function() {},
    .getitem = function(id) {
      stop("the error id is 5567")
      list(x = .worker_info$id)
    }
  )

  dl <- dataloader(ds(), batch_size = 10, num_workers = 2)
  iter <- dataloader_make_iter(dl)

  expect_error(
    dataloader_next(iter),
    class = "runtime_error",
    regexp = "5567"
  )
})

test_transports("woprker init function is respected", {
  if (cuda_is_available()) {
    skip_on_os("windows")
  }

  ds <- dataset(
    .length = function() {
      20
    },
    initialize = function() {},
    .getitem = function(id) {
      list(x = theid)
    }
  )

  worker_init_fn <- function(id) {
    theid <<- id * 2
  }

  dl <- dataloader(ds(),
    batch_size = 10, num_workers = 2,
    worker_init_fn = worker_init_fn
  )

  i <- 1
  expect_warning(class = "deprecated", {
    for (batch in enumerate(dl)) {
      expect_equal_to_tensor(batch$x, i * 2 * torch_ones(10))
      i <- i + 1
    }
  })
})

test_transports("dataloader timeout is respected", {
  if (cuda_is_available()) {
    skip_on_os("windows")
  }

  ds <- dataset(
    .length = function() {
      20
    },
    initialize = function() {},
    .getitem = function(id) {
      Sys.sleep(10)
      list(x = 1)
    }
  )

  dl <- dataloader(ds(),
    batch_size = 10, num_workers = 2,
    timeout = 5
  ) # (timeout is in miliseconds)

  iter <- dataloader_make_iter(dl)
  expect_error(
    dataloader_next(iter),
    class = "runtime_error",
    regexp = "timed out"
  )
})

test_transports("can return tensors in multiworker dataloaders", {
  if (cuda_is_available()) {
    skip_on_os("windows")
  }

  ds <- dataset(
    .length = function() {
      20
    },
    initialize = function() {},
    .getitem = function(id) {
      list(x = torch_scalar_tensor(1))
    }
  )

  dl <- dataloader(ds(), batch_size = 10, num_workers = 2)

  expect_warning(class = "deprecated", {
    for (batch in enumerate(dl)) {
      expect_equal_to_tensor(batch$x, torch_ones(10))
    }
  })
})

test_transports("can make reproducible runs", {
  # TODO: see https://github.com/r-lib/callr/issues/295
  # We can't really change when we acquire the seeds because that would break existing code too.
  skip_on_os("windows")
  
  if (cuda_is_available()) {
    skip_on_os("windows")
  }

  ds <- dataset(
    .length = function() {
      20
    },
    initialize = function() {},
    .getitem = function(id) {
      list(x = runif(1), y = torch_randn(1))
    }
  )

  dl <- dataloader(ds(), batch_size = 10, num_workers = 2)

  set.seed(1)
  iter <- dataloader_make_iter(dl)
  b1 <- dataloader_next(iter)

  set.seed(1)
  iter <- dataloader_make_iter(dl)
  b2 <- dataloader_next(iter)

  expect_equal(b1$x, b2$x)
  expect_equal_to_tensor(b1$y, b2$y)
})

test_transports("load packages in dataloader", {
  ds <- dataset(
    .length = function() {
      20
    },
    initialize = function() {},
    .getitem = function(id) {
      torch_tensor("coro" %in% (.packages()))
    }
  )

  dl <- dataloader(ds(), batch_size = 10, num_workers = 2)

  iter <- dataloader_make_iter(dl)
  b1 <- dataloader_next(iter)

  expect_equal(torch_any(b1)$item(), FALSE)

  dl <- dataloader(ds(), batch_size = 10, num_workers = 2, worker_packages = "coro")

  iter <- dataloader_make_iter(dl)
  b1 <- dataloader_next(iter)

  expect_equal(torch_all(b1)$item(), TRUE)
})

test_transports("globals can be found", {
  ds <- dataset(
    .length = function() {
      20
    },
    initialize = function() {},
    .getitem = function(id) {
      hello_fn()
    }
  )

  dl <- dataloader(ds(), batch_size = 10, num_workers = 2)

  iter <- dataloader_make_iter(dl)
  expect_error(
    b1 <- dataloader_next(iter)
  )

  expect_error(
    dl <- dataloader(ds(),
      batch_size = 10, num_workers = 2,
      worker_globals = c("hello", "world")
    ),
    class = "runtime_error"
  )

  hello_fn <- function() {
    torch_randn(5, 5)
  }

  dl <- dataloader(ds(), batch_size = 10, num_workers = 2, worker_globals = list(
    hello_fn = hello_fn
  ))

  iter <- dataloader_make_iter(dl)
  expect_tensor_shape(dataloader_next(iter), c(10, 5, 5))

  dl <- dataloader(ds(),
    batch_size = 10, num_workers = 2,
    worker_globals = "hello_fn"
  )
  iter <- dataloader_make_iter(dl)
  expect_tensor_shape(dataloader_next(iter), c(10, 5, 5))
})

test_transports("in-place ops work on multiworker dataloader batches", {
  if (cuda_is_available()) skip_on_os("windows")

  ds <- dataset(
    initialize = function() {
      self$x <- matrix(1:20, nrow = 4, ncol = 5)
    },
    .getitem = function(i) {
      torch_tensor(self$x[i, ], dtype = torch_float())
    },
    .length = function() { 4 }
  )

  dl <- dataloader(ds(), batch_size = 2, num_workers = 1)
  iter <- dataloader_make_iter(dl)
  batch <- dataloader_next(iter)

  expect_no_error(batch$add_(1))
  expect_no_error(batch$div_(2))
  expect_no_error(batch$mul_(3))
})

test_transports("derived tensors survive GC of original batch", {
  if (cuda_is_available()) skip_on_os("windows")

  ds <- dataset(
    initialize = function() {
      self$x <- matrix(1:20, nrow = 4, ncol = 5)
    },
    .getitem = function(i) {
      torch_tensor(self$x[i, ], dtype = torch_float())
    },
    .length = function() { 4 }
  )

  dl <- dataloader(ds(), batch_size = 2, num_workers = 1)
  iter <- dataloader_make_iter(dl)
  batch <- dataloader_next(iter)

  # Derive a new tensor, drop the original, force GC
  v <- batch$view(-1)
  expected <- as.numeric(v)
  rm(batch, iter, dl)
  gc()

  # v must still be valid — no segfault, correct values
  expect_equal(as.numeric(v), expected)
})

test_transports("zero-length tensors work with multiworker dataloader", {
  if (cuda_is_available()) skip_on_os("windows")

  ds <- dataset(
    initialize = function() {},
    .getitem = function(i) {
      list(
        x = torch_randn(5),
        empty = torch_tensor(numeric(0))
      )
    },
    .length = function() { 10 }
  )

  dl <- dataloader(ds(), batch_size = 5, num_workers = 1)
  iter <- dataloader_make_iter(dl)
  batch <- dataloader_next(iter)

  expect_tensor_shape(batch$x, c(5, 5))
  expect_equal(batch$empty$numel(), 0)
})

test_transports("requires_grad is preserved through multiworker dataloader", {
  if (cuda_is_available()) skip_on_os("windows")

  ds <- dataset(
    initialize = function() {
      self$x <- matrix(rnorm(40), nrow = 4, ncol = 10)
    },
    .getitem = function(i) {
      list(
        x = torch_tensor(self$x[i, ])$requires_grad_(TRUE),
        y = torch_tensor(self$x[i, ])
      )
    },
    .length = function() { 4 }
  )

  dl <- dataloader(ds(), batch_size = 2, num_workers = 1)
  iter <- dataloader_make_iter(dl)
  batch <- dataloader_next(iter)

  expect_true(batch$x$requires_grad)
  expect_false(batch$y$requires_grad)
})

test_transports("aliased tensors from custom collate preserve sharing through multiworker", {
  if (cuda_is_available()) skip_on_os("windows")

  ds <- dataset(
    initialize = function() {
      self$x <- matrix(rnorm(40), nrow = 4, ncol = 10)
    },
    .getitem = function(i) {
      torch_tensor(self$x[i, ])
    },
    .length = function() { 4 }
  )

  # Collate that returns the same tensor in two slots
  my_collate <- function(batch) {
    t <- torch_stack(batch)
    list(a = t, b = t)
  }

  dl <- dataloader(ds(), batch_size = 2, num_workers = 1, collate_fn = my_collate)
  iter <- dataloader_make_iter(dl)
  batch <- dataloader_next(iter)

  # In-place update on a should be visible through b
  batch$a$add_(100)
  expect_equal(as.numeric(batch$a), as.numeric(batch$b))
})

test_transports("all standard dtypes roundtrip through multiworker dataloader", {
  if (cuda_is_available()) skip_on_os("windows")

  ds <- dataset(
    initialize = function() {
      self$x <- rnorm(40)
    },
    .getitem = function(i) {
      v <- self$x[((i-1)*10 + 1):(i*10)]
      list(
        float32 = torch_tensor(v, dtype = torch_float()),
        float64 = torch_tensor(v, dtype = torch_double()),
        int8    = torch_tensor(as.integer(v), dtype = torch_int8()),
        uint8   = torch_tensor(abs(as.integer(v)), dtype = torch_uint8()),
        int16   = torch_tensor(as.integer(v), dtype = torch_int16()),
        int32   = torch_tensor(as.integer(v), dtype = torch_int32()),
        int64   = torch_tensor(as.integer(v), dtype = torch_int64()),
        bool    = torch_tensor(v > 0, dtype = torch_bool())
      )
    },
    .length = function() { 4 }
  )

  dl <- dataloader(ds(), batch_size = 2, num_workers = 1)
  iter <- dataloader_make_iter(dl)
  batch <- dataloader_next(iter)

  expect_true(batch$float32$dtype == torch_float())
  expect_true(batch$float64$dtype == torch_double())
  expect_true(batch$int8$dtype    == torch_int8())
  expect_true(batch$uint8$dtype   == torch_uint8())
  expect_true(batch$int16$dtype   == torch_int16())
  expect_true(batch$int32$dtype   == torch_int32())
  expect_true(batch$int64$dtype   == torch_int64())
  expect_true(batch$bool$dtype    == torch_bool())
})

test_transports("scalar tensors work with multiworker dataloader", {
  if (cuda_is_available()) skip_on_os("windows")

  ds <- dataset(
    initialize = function() {
      self$x <- rnorm(10)
    },
    .getitem = function(i) {
      torch_tensor(self$x[i])
    },
    .length = function() { 10 }
  )

  # Custom collate that reduces to a scalar
  my_collate <- function(batch) {
    torch_mean(torch_stack(batch))
  }

  dl <- dataloader(ds(), batch_size = 5, num_workers = 1, collate_fn = my_collate)
  iter <- dataloader_make_iter(dl)
  batch <- dataloader_next(iter)

  expect_equal(length(batch$shape), 0)  # 0-dim scalar
  expect_true(is_torch_tensor(batch))
})

test_transports("views keep their values through multiworker dataloader", {
  if (cuda_is_available()) skip_on_os("windows")

  ds <- dataset(
    initialize = function() {},
    .getbatch = function(index) {
      x <- torch_arange(1, 12)$reshape(c(4, 3))
      list(
        rows = x[3:4, ],
        cols = x[, 2:3],
        transposed = x$t(),
        expanded = x[, 1:1]$expand(c(4, 5))
      )
    },
    .length = function() { 2 }
  )

  iter <- dataloader_make_iter(dataloader(ds(), num_workers = 1))
  batch <- dataloader_next(iter)

  x <- torch_arange(1, 12)$reshape(c(4, 3))
  expect_equal_to_tensor(batch$rows, x[3:4, ])
  expect_equal_to_tensor(batch$cols, x[, 2:3])
  expect_equal_to_tensor(batch$transposed, x$t())
  expect_equal_to_tensor(batch$expanded, x[, 1:1]$expand(c(4, 5)))
})

test_transports("aliased non-contiguous views preserve sharing through multiworker", {
  if (cuda_is_available()) skip_on_os("windows")

  ds <- dataset(
    initialize = function() {
      self$x <- matrix(rnorm(40), nrow = 4, ncol = 10)
    },
    .getitem = function(i) {
      torch_tensor(self$x[i, ])
    },
    .length = function() { 4 }
  )

  # Collate returns the same non-contiguous view in both slots
  my_collate <- function(batch) {
    t <- torch_stack(batch)
    v <- t[, 1:5]
    list(a = v, b = v)
  }

  dl <- dataloader(ds(), batch_size = 2, num_workers = 1, collate_fn = my_collate)
  iter <- dataloader_make_iter(dl)
  batch <- dataloader_next(iter)

  batch$a$add_(100)
  expect_equal(as.numeric(batch$a), as.numeric(batch$b))
})

test_transports("tensors of every other dtype keep their values", {
  iter <- batch_iter(function(i) {
    x <- torch_tensor(c(1.5, -2, 0.25))
    list(
      half = x$to(dtype = torch_float16()),
      cfloat = torch_complex(x, x + 1),
      long = torch_tensor(1:3),
      cdouble = torch_complex(x$double(), x$double() + 1),
      double = x$double()
    )
  })
  batch <- dataloader_next(iter)
  x <- c(1.5, -2, 0.25)
  gc()

  expect_true(batch$half$dtype == torch_float16())
  expect_equal(as.numeric(batch$half$to(dtype = torch_float32())), x)
  expect_true(batch$cfloat$dtype == torch_cfloat())
  expect_equal(as.vector(as_array(batch$cfloat)), complex(real = x, imaginary = x + 1))
  expect_equal(as.integer(batch$long), 1:3)
  expect_true(batch$cdouble$dtype == torch_cdouble())
  expect_equal(as.vector(as_array(batch$cdouble)), complex(real = x, imaginary = x + 1))
  expect_true(batch$double$dtype == torch_float64())
  expect_equal(as.numeric(batch$double), x)
})

test_transports("R objects cross unchanged", {
  objects <- list(
    c(a = "x", b = NA),
    factor(c("u", "v", "u"), levels = c("v", "u")),
    as.Date("2026-01-02") + 0:1,
    as.POSIXlt("2026-01-02 03:04:05", tz = "UTC"),
    data.frame(n = 1:2, s = c("a", "b"), row.names = c("r1", "r2")),
    structure(list(1, list(b = NULL)), class = "custom", extra = "attribute"),
    numeric_version(c("1.2.3", "4.5")),
    NULL,
    quote(f(x))
  )
  iter <- batch_iter(function(i) objects[[i]], n = 9, worker_globals = list(objects = objects))
  for (object in objects[1:7]) {
    expect_identical(dataloader_next(iter), object)
  }
  expect_null(dataloader_next(iter))
  expect_identical(dataloader_next(iter), objects[[9]])
})

test_transports("tensors keep their place in lists with attributes", {
  iter <- batch_iter(function(i) {
    x <- torch_ones(2)
    df <- data.frame(id = 1:2)
    df$x <- list(x, torch_zeros(1))
    structure(
      list(x = x, df = df, nested = structure(list(y = x), class = "inner")),
      class = "outer"
    )
  })
  batch <- dataloader_next(iter)
  expect_s3_class(batch, "outer")
  expect_s3_class(batch$nested, "inner")
  expect_s3_class(batch$df, "data.frame")
  expect_equal_to_tensor(batch$df$x[[2]], torch_zeros(1))
  batch$x$add_(1)
  expect_equal(as.numeric(batch$nested$y), c(2, 2))
  expect_equal(as.numeric(batch$df$x[[1]]), c(2, 2))
})

test_transports("a failing init function is an error", {
  expect_error(
    batch_iter(
      function(i) i,
      num_workers = 2,
      worker_init_fn = function(id) if (id == 2) stop("init 8843")
    ),
    class = "runtime_error",
    regexp = "8843"
  )
})

test_transports("an exhausted iterator stays exhausted", {
  iter <- batch_iter(function(i) torch_tensor(i), n = 3, num_workers = 2)
  out <- vapply(1:3, function(i) dataloader_next(iter)$item(), numeric(1))
  expect_equal(out, 1:3)
  expect_null(dataloader_next(iter))
  expect_null(dataloader_next(iter))
})

test_that("a batch can be an nn_module when it is serialized", {
  local_transport("serialized")
  iter <- batch_iter(function(i) {
    module <- nn_linear(2, 1)
    nn_init_constant_(module$weight, 3)
    module
  })
  expect_equal(as.numeric(dataloader_next(iter)$weight), c(3, 3))
})

test_that("serialized workers exit when an iterator is dropped early", {
  skip_on_os("windows")
  local_transport("serialized")
  iter <- batch_iter(function(i) torch_ones(1e5), num_workers = 2)
  dataloader_next(iter)
  workers <- iter$.__enclos_env__$private$workers
  pids <- vapply(workers, function(x) x$session$get_pid(), integer(1))
  expect_true(all(tools::pskill(pids, 0)))
  rm(iter, workers)
  gc()
  gc()
  expect_exited(pids)
})

test_that("mizu is used when it is installed", {
  skip_if_not_installed("mizu", "0.1.1.9000")
  withr::local_options(torch.dataloader_use_mizu = NULL)
  iter <- batch_iter(function(i) torch_tensor(i))
  expect_s3_class(iter, "MizuDataLoaderIter")
  expect_equal(dataloader_next(iter)$item(), 1)
})

test_that("batches are quietly serialized when mizu is not installed", {
  withr::local_options(torch.dataloader_use_mizu = NULL)
  local_mocked_bindings(is_installed = function(...) FALSE, .package = "rlang")
  expect_silent(iter <- batch_iter(function(i) torch_tensor(i)))
  expect_false(inherits(iter, "MizuDataLoaderIter"))
  expect_equal(dataloader_next(iter)$item(), 1)
})

test_that("the option turns mizu off without looking for it", {
  withr::local_options(torch.dataloader_use_mizu = FALSE)
  local_mocked_bindings(
    is_installed = function(...) stop("looked for mizu"),
    check_installed = function(...) stop("looked for mizu"),
    .package = "rlang"
  )
  expect_false(use_mizu())
})

test_that("a request for a missing or old mizu is an error", {
  withr::local_options(
    torch.dataloader_use_mizu = TRUE,
    rlib_restart_package_not_found = FALSE
  )
  local_mocked_bindings(
    check_installed = function(pkg, reason, version) {
      rlang::abort(paste(pkg, version, reason))
    },
    .package = "rlang"
  )
  expect_error(batch_iter(function(i) i), "mizu 0.1.1.9000 to use `options")
})

test_that("sockets take precedence over mizu, and transfer batches", {
  withr::local_options(
    torch.dataloader_use_socket_con = TRUE,
    torch.dataloader_use_mizu = TRUE
  )
  local_mocked_bindings(use_mizu = function() stop("looked for mizu"))
  iter <- batch_iter(
    function(i) list(x = torch_tensor(i), label = factor("a")),
    n = 5,
    num_workers = 2
  )
  for (i in 1:5) {
    batch <- dataloader_next(iter)
    expect_equal(batch$x$item(), i)
    expect_identical(batch$label, factor("a"))
  }
  expect_null(dataloader_next(iter))
})

test_that("multi-worker dataloaders work in a library without mizu", {
  skip_on_os("windows")
  skip_if(nzchar(system.file(package = "mizu", lib.loc = .Library)))

  lib <- withr::local_tempdir()
  packages <- unlist(lapply(setdiff(.libPaths(), .Library), list.files, full.names = TRUE))
  packages <- packages[!duplicated(basename(packages)) & basename(packages) != "mizu"]
  file.symlink(packages, file.path(lib, basename(packages)))

  out <- callr::r(
    function() {
      options(warn = 2)
      library(torch)
      ds <- dataset(
        initialize = function() {},
        .getitem = function(i) torch_tensor(i),
        .length = function() 4
      )
      iter <- dataloader_make_iter(dataloader(ds(), batch_size = 2, num_workers = 2))
      batches <- list(dataloader_next(iter), dataloader_next(iter))
      list(
        mizu = nzchar(system.file(package = "mizu")),
        class = class(iter),
        values = lapply(batches, as.numeric),
        end = dataloader_next(iter)
      )
    },
    libpath = c(lib, .Library),
    stderr = err <- withr::local_tempfile()
  )
  expect_false(out$mizu)
  expect_false("MizuDataLoaderIter" %in% out$class)
  expect_equal(out$values, list(c(1, 2), c(3, 4)))
  expect_null(out$end)
  expect_identical(readLines(err), character())
})
