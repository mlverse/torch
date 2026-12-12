# Rscript bench/eager-training.R [cpu|cuda]
library(torch)
torch_set_num_threads(1)
device <- commandArgs(TRUE)[1]
if (is.na(device)) device <- "cpu"

train <- function(net, x, y, steps) {
  opt <- optim_sgd(net$parameters, lr = 0.01)
  for (i in seq_len(steps)) {
    opt$zero_grad(set_to_none = FALSE)
    loss <- nnf_cross_entropy(net(x), y)
    loss$backward()
    opt$step()
  }
  loss$item()
}

network <- function(model) {
  if (model == "mlp") {
    return(nn_sequential(
      nn_linear(64, 64), nn_relu(), nn_linear(64, 64), nn_relu(), nn_linear(64, 8)
    ))
  }
  nn_sequential(
    nn_conv2d(3, 16, 3), nn_relu(), nn_max_pool2d(2), nn_conv2d(16, 32, 3),
    nn_relu(), nn_adaptive_avg_pool2d(c(1, 1)), nn_flatten(), nn_linear(32, 8)
  )
}

for (model in c("mlp", "conv")) {
  torch_manual_seed(24)
  y <- torch_randint(1, 9, 32, dtype = torch_long(), device = device)
  if (model == "mlp") {
    x <- torch_randn(32, 64, device = device)
    steps <- 1000L
  } else {
    x <- torch_randn(32, 3, 24, 24, device = device)
    steps <- 250L
  }
  train(network(model)$to(device = device), x, y, 25L)
  for (trial in 1:4) {
    torch_manual_seed(1234)
    net <- network(model)$to(device = device)
    if (device == "cuda") cuda_synchronize()
    elapsed <- system.time(loss <- train(net, x, y, steps))[["elapsed"]]
    cat(sprintf("model=%s trial=%d elapsed=%.3f loss=%.12f\n", model, trial, elapsed, loss))
  }
}
