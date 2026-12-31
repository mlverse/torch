batch_dataset <- dataset(
  initialize = function(fn, n) {
    self$fn <- fn
    self$n <- n
  },
  .getbatch = function(index) self$fn(index),
  .length = function() self$n
)

batch_iter <- function(fn, ..., n = 10, num_workers = 1) {
  dl <- dataloader(
    batch_dataset(fn, n),
    num_workers = num_workers,
    collate_fn = identity,
    ...
  )
  dataloader_make_iter(dl)
}

expect_exited <- function(pids, timeout = 10) {
  deadline <- Sys.time() + timeout
  while (any(tools::pskill(pids, 0)) && Sys.time() < deadline) Sys.sleep(0.1)
  expect_false(any(tools::pskill(pids, 0)))
}
