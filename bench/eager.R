# Rscript bench/eager.R [cpu|cuda]
library(torch)
device <- commandArgs(TRUE)[1]
if (is.na(device)) device <- "cpu"
torch_set_num_threads(1)
sync <- function() if (device == "cuda") cuda_synchronize()
measure <- function(label, run, n = 10000L) {
  run(200L)
  sync()
  times <- replicate(5, {
    start <- proc.time()[["elapsed"]]
    run(n)
    sync()
    (proc.time()[["elapsed"]] - start) * 1e6 / n
  })
  cat(device, label, median(times), "us\n")
}

x <- torch_ones(16, 16, device = device)
w <- torch_eye(16, device = device)
measure("relu", function(n) for (i in seq_len(n)) torch_relu(x))
measure("add", function(n) for (i in seq_len(n)) torch_add(x, x))
measure("method", function(n) for (i in seq_len(n)) x$relu())
measure("shape", function(n) for (i in seq_len(n)) x$shape)
measure("block", function(n) {
  for (i in seq_len(n)) torch_relu(torch_add(torch_mm(x, w), x))
})
measure("contiguous", function(n) for (i in seq_len(n)) x$is_contiguous())
measure("requires_grad", function(n) for (i in seq_len(n)) x$requires_grad)
