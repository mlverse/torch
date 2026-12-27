# Run against separately installed builds on a Mac with an available MPS device.
library(torch)
stopifnot(backends_mps_is_available())
torch_set_num_threads(1)
set.seed(123)

matrix_data <- matrix(runif(512^2), 512, 512)
vector_data <- runif(512^2)
matrix_tensor <- torch_tensor(matrix_data, device = "mps")
vector_tensor <- torch_tensor(vector_data, device = "mps")
backends_mps_synchronize()
stopifnot(
  isTRUE(all.equal(as_array(matrix_tensor), matrix_data, tolerance = 1e-6)),
  isTRUE(all.equal(as_array(vector_tensor), vector_data, tolerance = 1e-6))
)

operations <- list(
  construct_matrix = function() torch_tensor(matrix_data, device = "mps"),
  construct_vector = function() torch_tensor(vector_data, device = "mps"),
  export_matrix = function() as_array(matrix_tensor),
  export_vector = function() as_array(vector_tensor)
)
run <- compiler::cmpfun(function(f, n) {
  for (i in seq_len(n)) result <- f()
  invisible(result)
})
for (f in operations) {
  run(f, 10L)
  backends_mps_synchronize()
}
cat("trial,operation,microseconds_per_call\n")
for (trial in seq_len(3)) {
  order <- if (trial %% 2L) names(operations) else rev(names(operations))
  for (name in order) {
    gc(FALSE)
    backends_mps_synchronize()
    start <- proc.time()[["elapsed"]]
    run(operations[[name]], 50L)
    backends_mps_synchronize()
    elapsed <- proc.time()[["elapsed"]] - start
    cat(sprintf("%d,%s,%.3f\n", trial, name, elapsed * 1e6 / 50))
  }
}
