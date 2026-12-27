# Run against separately installed builds with the same LibTorch and Lantern.
library(torch)
torch_set_num_threads(1)
set.seed(123)

small <- matrix(runif(256), 16, 16)
vector <- runif(1000000)
medium <- matrix(runif(256^2), 256, 256)
large <- matrix(runif(1024^2), 1024, 1024)
volume <- array(runif(64 * 64 * 16), c(64, 64, 16))
integer <- matrix(sample.int(100, 256^2, replace = TRUE), 256, 256)
logical <- medium > 0.5
raw <- as.raw(sample.int(256, 256^2, replace = TRUE) - 1L)
complex_data <- medium + medium * 1i

small_t <- torch_tensor(small)
vector_t <- torch_tensor(vector)
medium_t <- torch_tensor(medium)
large_t <- torch_tensor(large)
large_double <- torch_tensor(large, dtype = torch_double())
volume_t <- torch_tensor(volume)
integer_t <- torch_tensor(integer, dtype = torch_int())
logical_t <- torch_tensor(logical)
raw_t <- torch_tensor(raw)
complex_t <- torch_tensor(complex_data)
transposed <- medium_t$t()

operations <- list(
  construct_scalar = function() torch_tensor(1),
  construct_small = function() torch_tensor(small),
  construct_vector = function() torch_tensor(vector),
  construct_medium = function() torch_tensor(medium),
  construct_large = function() torch_tensor(large),
  construct_double = function() torch_tensor(large, dtype = torch_double()),
  construct_volume = function() torch_tensor(volume),
  construct_integer = function() torch_tensor(integer),
  construct_logical = function() torch_tensor(logical),
  construct_raw = function() torch_tensor(raw),
  construct_complex = function() torch_tensor(complex_data),
  export_small = function() as_array(small_t),
  export_vector = function() as_array(vector_t),
  export_medium = function() as_array(medium_t),
  export_large = function() as_array(large_t),
  export_double = function() as_array(large_double),
  export_volume = function() as_array(volume_t),
  export_integer = function() as_array(integer_t),
  export_logical = function() as_array(logical_t),
  export_raw = function() as_array(raw_t),
  export_complex = function() as_array(complex_t),
  export_transposed = function() as_array(transposed)
)
iterations <- c(30000L, 10000L, 200L, 500L, 50L, 50L, 500L, 1500L,
                1500L, 10000L, 200L, 6000L, 200L, 500L, 50L, 50L, 500L,
                500L, 500L, 3000L, 200L, 500L)
run <- compiler::cmpfun(function(f, n) {
  for (i in seq_len(n)) result <- f()
  invisible(result)
})
for (i in seq_along(operations)) run(operations[[i]], min(iterations[i], 20L))
cat("trial,operation,iterations,microseconds_per_call\n")
for (trial in seq_len(3)) {
  order <- if (trial %% 2L) seq_along(operations) else rev(seq_along(operations))
  for (i in order) {
    gc(FALSE)
    t <- proc.time()[["elapsed"]]
    run(operations[[i]], iterations[i])
    elapsed <- proc.time()[["elapsed"]] - t
    cat(sprintf("%d,%s,%d,%.6f\n", trial, names(operations)[i], iterations[i],
                elapsed * 1e6 / iterations[i]))
  }
}
if (capabilities("profmem")) {
  for (name in c("export_large", "export_double", "export_volume")) {
    gc(FALSE)
    path <- tempfile()
    Rprofmem(path, threshold = 1000)
    run(operations[[name]], 10L)
    Rprofmem(NULL)
    records <- readLines(path)
    unlink(path)
    allocated <- grepl("^[0-9]+ ", records)
    cat(sprintf("allocation,%s,%d,%.0f\n", name, sum(allocated),
                sum(as.numeric(sub(" .*", "", records[allocated])))), file = stderr())
  }
}
