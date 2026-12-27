# Compare installed builds with the same LibTorch/Lantern runtime, for example:
# R_LIBS=/path/to/library TORCH_HOME=/path/to/runtime Rscript bench/bench-scalar-arguments.R
library(torch)
torch_set_num_threads(1)
torch_manual_seed(123)

x <- torch_randn(2, 2)
y <- torch_randn(2, 2)
assignment <- torch_randn(2, 2)
explicit <- torch:::torch_scalar(0.5)

model <- nn_sequential(
  nn_linear(64, 64), nn_relu(), nn_linear(64, 64), nn_relu(), nn_linear(64, 8)
)
optimizer <- optim_sgd(model$parameters, lr = 0.001)
input <- torch_randn(32, 64)
target <- torch_randn(32, 8)

operations <- list(
  add_integer = function(i) torch_add(x, 2L),
  add_double = function(i) torch_add(x, 0.5),
  add_varying = function(i) torch_add(x, i / 100),
  add_tensor_alpha = function(i) torch_add(x, y, alpha = 0.25),
  add_explicit_scalar = function(i) torch_add(x, explicit),
  add_method = function(i) x$add(2, alpha = 0.5),
  multiply = function(i) torch_mul(x, 0.5),
  divide_floor = function(i) torch_div(x, 2, rounding_mode = "floor"),
  clamp = function(i) torch_clamp(x, min = -0.5, max = 0.5),
  fill = function(i) assignment$fill_(i %% 2L),
  index_assignment = function(i) {
    assignment[1, 1] <- 0.25
    invisible(assignment)
  },
  construct_scalar = function(i) torch:::torch_scalar(0.5),
  relu = function(i) torch_relu(x),
  train_step = function(i) {
    optimizer$zero_grad()
    loss <- nnf_mse_loss(model(input), target)
    loss$backward()
    optimizer$step()
  }
)
iterations <- c(rep(50000L, length(operations) - 1L), 600L)
run <- compiler::cmpfun(function(f, n) {
  for (i in seq_len(n)) result <- f(i)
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
cat(sprintf("loss,%.9f\n", nnf_mse_loss(model(input), target)$item()), file = stderr())
