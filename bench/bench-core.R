# Run separately against each installed build, using the same native runtime:
# R_LIBS=/path/to/library Rscript bench/bench-core.R
library(torch)
torch_set_num_threads(1)
torch_manual_seed(123)

x <- torch_randn(2, 2)
y <- torch_randn(2, 2)
small <- torch_randn(16, 16)
a <- torch_randn(100, 100)
index <- 1L
values <- c(1, 2, 3, 4)
matrix_values <- matrix(seq_len(100), 10, 10)
device <- torch_device("cpu")
parameter <- torch_tensor(1, requires_grad = TRUE)
parameter$grad <- torch_ones(1)
grad <- parameter$grad

# Use a separate tensor for in-place indexing assignment.
assignment <- torch_randn(16, 16)

operations <- list(
  shape = function() x$shape,
  ndim = function() x$ndim,
  size = function() x$size(),
  dtype = function() x$dtype,
  device = function() x$device,
  device_type = function() device$type,
  add = function() torch_add(x, y),
  all = function() x$all(),
  literal_index = function() small[1, 1],
  variable_index = function() small[index, index],
  index_assignment = function() {
    assignment[1, 1] <- 3
    invisible(assignment)
  },
  construct_vector = function() torch_tensor(values),
  construct_matrix = function() torch_tensor(matrix_values),
  array_small = function() as_array(small),
  array_medium = function() as_array(a),
  gradient = function() parameter$grad,
  undefined_check = function() is_undefined_tensor(grad)
)

model <- nn_sequential(
  nn_linear(64, 64), nn_relu(), nn_linear(64, 64), nn_relu(), nn_linear(64, 8)
)
optimizer <- optim_sgd(model$parameters, lr = 0.001)
input <- torch_randn(32, 64)
target <- torch_randn(32, 8)
operations$train_step <- function() {
  optimizer$zero_grad()
  loss <- nnf_mse_loss(model(input), target)
  loss$backward()
  optimizer$step()
}

iterations <- rep(10000L, length(operations))
iterations[length(operations)] <- 300L
run <- compiler::cmpfun(function(f, n) {
  for (i in seq_len(n)) result <- f()
  invisible(result)
})

for (i in seq_along(operations)) {
  run(operations[[i]], min(iterations[i], 500L))
}
cat("trial,operation,iterations,microseconds_per_call\n")
for (trial in seq_len(6)) {
  order <- if (trial %% 2L) seq_along(operations) else rev(seq_along(operations))
  for (i in order) {
    gc(FALSE)
    start <- proc.time()[["elapsed"]]
    run(operations[[i]], iterations[i])
    elapsed <- proc.time()[["elapsed"]] - start
    cat(sprintf("%d,%s,%d,%.5f\n", trial, names(operations)[i], iterations[i],
                elapsed * 1e6 / iterations[i]))
  }
}
