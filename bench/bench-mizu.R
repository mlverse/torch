#!/usr/bin/env Rscript
# Benchmark: mizu vs serialized (callr) transport for multi-worker dataloaders.

library(torch)

batch_dataset <- dataset(
  initialize = function(p, n_batches) {
    self$p <- p
    self$n_batches <- n_batches
  },
  .getbatch = function(index) torch_ones(32, self$p),
  .length = function() self$n_batches
)

elapsed <- function(expr) system.time(expr)[["elapsed"]]

bench_transport <- function(use_mizu, p, n_batches, n_reps = 3) {
  options(torch.dataloader_use_mizu = use_mizu)
  dl <- dataloader(batch_dataset(p, n_batches), num_workers = 2)
  times <- replicate(n_reps, {
    first <- elapsed({
      iter <- dataloader_make_iter(dl)
      dataloader_next(iter)
    })
    rest <- elapsed(while (!is.null(dataloader_next(iter))) {})
    c(first = first, rest = rest)
  })
  apply(times, 1, median)
}

configs <- list(
  list(p = 1e3, n_batches = 200),
  list(p = 1e5, n_batches = 100),
  list(p = 1e6, n_batches = 20)
)

cat("Batches after the first, with 2 workers. Startup includes the first batch.\n\n")
cat("| MB/batch | Batches | Serialized | mizu | Speedup | Serialized startup | mizu startup |\n")
cat("|---|---|---|---|---|---|---|\n")

for (cfg in configs) {
  serialized <- bench_transport(FALSE, cfg$p, cfg$n_batches)
  mizu <- bench_transport(TRUE, cfg$p, cfg$n_batches)
  cat(sprintf(
    "| %.1f | %d | %.3fs | %.3fs | %.2fx | %.2fs | %.2fs |\n",
    32 * cfg$p * 4 / 1024^2, cfg$n_batches - 1,
    serialized[["rest"]], mizu[["rest"]], serialized[["rest"]] / mizu[["rest"]],
    serialized[["first"]], mizu[["first"]]
  ))
}
