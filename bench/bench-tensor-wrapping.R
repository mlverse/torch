# Run in separate processes against each installed torch build, keeping the
# LibTorch version, Lantern binary, and thread count identical.
library(torch)
torch_set_num_threads(1)
torch_manual_seed(123)

x <- torch_randn(2, 2)
y <- torch_randn(2, 2)
parameter <- torch_tensor(1, requires_grad = TRUE)
parameter$grad <- torch_ones(1)

mlp <- nn_sequential(
  nn_linear(64, 64), nn_relu(), nn_linear(64, 64), nn_relu(), nn_linear(64, 8)
)
mlp_optimizer <- optim_sgd(mlp$parameters, lr = 0.001)
mlp_input <- torch_randn(32, 64)
mlp_target <- torch_randn(32, 8)

conv <- nn_sequential(
  nn_conv2d(3, 8, 3, padding = 1), nn_relu(),
  nn_conv2d(8, 8, 3, padding = 1), nn_relu(),
  nn_adaptive_avg_pool2d(1), nn_flatten(), nn_linear(8, 4)
)
conv_optimizer <- optim_sgd(conv$parameters, lr = 0.001)
conv_input <- torch_randn(4, 3, 16, 16)
conv_target <- torch_randn(4, 4)

train_step <- function(model, optimizer, input, target) {
  optimizer$zero_grad()
  loss <- nnf_mse_loss(model(input), target)
  loss$backward()
  optimizer$step()
  invisible(loss)
}

operations <- list(
  relu = function() torch_relu(x),
  add = function() torch_add(x, y),
  clone = function() x$clone(),
  view = function() x$view(c(4L)),
  matmul = function() torch_matmul(x, y),
  in_place = function() x$relu_(),
  grad = function() parameter$grad,
  construct = function() torch_ones(2, 2),
  mlp = function() train_step(mlp, mlp_optimizer, mlp_input, mlp_target),
  conv = function() train_step(conv, conv_optimizer, conv_input, conv_target)
)
iterations <- c(rep(100000L, 8), 600L, 200L)
run <- compiler::cmpfun(function(f, n) {
  for (i in seq_len(n)) result <- f()
  invisible(result)
})

for (i in seq_along(operations)) {
  run(operations[[i]], min(iterations[i], 1000L))
}
cat("trial,operation,iterations,microseconds_per_call\n")
for (trial in seq_len(3)) {
  order <- if (trial %% 2L) seq_along(operations) else rev(seq_along(operations))
  for (i in order) {
    gc(FALSE)
    start <- proc.time()[["elapsed"]]
    run(operations[[i]], iterations[i])
    elapsed <- proc.time()[["elapsed"]] - start
    cat(sprintf("%d,%s,%d,%.6f\n", trial, names(operations)[i], iterations[i],
                elapsed * 1e6 / iterations[i]))
  }
}

cat(sprintf("loss,mlp,%.9f,conv,%.9f\n",
            nnf_mse_loss(mlp(mlp_input), mlp_target)$item(),
            nnf_mse_loss(conv(conv_input), conv_target)$item()), file = stderr())

# Retain the outputs until after garbage collection to measure the live R heap
# cells occupied by the wrappers. This does not count native tensor storage.
n <- 50000L
retained <- vector("list", n)
start <- gc(full = TRUE)
for (i in seq_len(n)) retained[[i]] <- torch_relu(x)
end <- gc(full = TRUE)
cat(sprintf("retained,%d,Ncells,%d,Vcells,%d\n", n,
            end[1, "used"] - start[1, "used"],
            end[2, "used"] - start[2, "used"]), file = stderr())
