# Parallel dataloader over mizu channels: one persistent worker per channel,
# each with at most one message outstanding in each direction.

use_mizu <- function() {
  version <- "0.1.1.9000"
  option <- getOption("torch.dataloader_use_mizu")
  if (is.null(option)) {
    return(rlang::is_installed("mizu", version = version))
  }
  if (!isTRUE(option)) {
    return(FALSE)
  }
  rlang::check_installed(
    "mizu",
    reason = "to use `options(torch.dataloader_use_mizu = TRUE)`.",
    version = version
  )
  TRUE
}

mizu_opt_out <- c(
  i = "Set `options(torch.dataloader_use_mizu = FALSE)` to transfer batches without mizu."
)

MizuDataLoaderIter <- R6::R6Class(
  classname = "MizuDataLoaderIter",
  inherit = BaseDataLoaderIter,
  lock_objects = FALSE,
  public = list(
    initialize = function(loader) {
      super$initialize(loader)

      self$.dataset_fetcher <- MapDatasetFetcher$new(
        self$.dataset,
        self$.auto_collation,
        self$.collate_fn,
        self$.drop_last
      )

      # Release the workers of iterators that are no longer reachable.
      gc()

      # mizu refuses a tensor held in an environment, and a dataset's enclosing
      # environments often have some that the worker never uses. serialize()
      # sends those as null pointers.
      config <- serialize(
        list(
          num_workers = self$.num_workers,
          packages = self$.worker_packages,
          globals = self$.worker_globals,
          init_fn = self$.worker_init_fn,
          fetcher = self$.dataset_fetcher$fetch
        ),
        NULL,
        xdr = FALSE
      )

      for (id in seq_len(self$.num_workers)) {
        seed <- sample.int(1e6, 1)
        private$channels[[id]] <- with_mizu_opt_out(
          "Failed starting the worker.",
          mizu::mizu_channel(
            quote(torch:::mizu_dataloader_worker(ch)),
            capacity = 2L,
            launcher = mizu::mizu_launcher(stdout = FALSE)
          )
        )
        private$send(id, list(id = id, seed = seed, config = config))
      }
      for (id in seq_len(self$.num_workers)) {
        private$receive(id, Inf, "Failed starting the worker.", mizu_opt_out)
      }
    },
    .next_data = function() {
      private$add_tasks()
      if (length(private$tasks) == 0) {
        return(coro::exhausted())
      }

      # The task stays first in the queue if this times out.
      id <- private$tasks[[1]]
      timeout <- if (self$.timeout < 0) Inf else self$.timeout / 1000
      result <- private$receive(id, timeout, "Error when getting dataset item.")
      # Keeps the worker busy while the caller uses this batch.
      private$add_tasks()
      mizu_unpack_batch(result)
    }
  ),
  private = list(
    channels = list(),
    idle = integer(),
    tasks = integer(),
    sampler_done = FALSE,
    add_tasks = function() {
      while (length(private$idle) > 0 && !private$sampler_done) {
        private$add_task()
      }
    },
    add_task = function() {
      index <- self$.next_index()
      if (is_exhausted(index)) {
        private$sampler_done <- TRUE
        return(invisible())
      }
      id <- private$idle[[1]]
      private$send(id, list(index = index))
      private$idle <- private$idle[-1]
      private$tasks <- c(private$tasks, id)
    },
    send = function(id, x) {
      sent <- with_mizu_opt_out(
        "Failed sending to the worker.",
        mizu::mizu_send(private$channels[[id]], x)
      )
      if (mizu::mizu_is_sentinel(sent)) {
        runtime_error("dataloader worker {id} exited unexpectedly.")
      }
    },
    receive = function(id, timeout, error_message, hint = NULL) {
      result <- mizu::mizu_recv(private$channels[[id]], timeout)
      if (inherits(result, "mizu_timeout")) {
        runtime_error("dataloader worker timed out.")
      }
      if (mizu::mizu_is_sentinel(result)) {
        rlang::abort(
          c(glue::glue("dataloader worker {id} exited unexpectedly."), hint),
          class = "runtime_error"
        )
      }
      if (mizu::mizu_is_remote_error(result)) {
        abort_worker_error(
          glue::glue("dataloader worker {id} failed."),
          result,
          hint
        )
      }
      private$tasks <- private$tasks[private$tasks != id]
      private$idle <- c(private$idle, id)
      if (!is.null(result$send_error)) {
        abort_worker_error(
          "Failed sending a batch from the worker.",
          unserialize(result$send_error),
          mizu_opt_out
        )
      }
      if (!is.null(result$error)) {
        abort_worker_error(error_message, unserialize(result$error), hint)
      }
      result
    }
  )
)

with_mizu_opt_out <- function(message, expr) {
  tryCatch(
    expr,
    error = function(e) abort_worker_error(message, e, mizu_opt_out)
  )
}

# The worker process. Returning closes the channel and ends the process.
mizu_dataloader_worker <- function(ch) {
  reply <- function(expr) {
    result <- tryCatch(expr, error = function(e) list(error = serialize(e, NULL)))
    # A batch can also fail to send, for example when shared memory is full.
    tryCatch(
      mizu::mizu_send(ch, result),
      error = function(e) {
        mizu::mizu_send(ch, list(send_error = serialize(e, NULL)))
      }
    )
  }

  fetcher <- NULL
  reply({
    fetcher <- mizu_dataloader_worker_init(mizu::mizu_recv(ch))
    list()
  })

  repeat {
    task <- mizu::mizu_recv(ch)
    if (mizu::mizu_is_sentinel(task)) {
      return(invisible())
    }
    reply(mizu_pack_batch(fetcher(task$index)))
  }
}

mizu_dataloader_worker_init <- function(message) {
  library(torch)
  config <- unserialize(message$config)
  worker_info <- list(
    id = message$id,
    workers = config$num_workers,
    seed = message$seed
  )
  list2env(list(.worker_info = worker_info), envir = globalenv())

  torch_set_num_threads(1)
  set.seed(message$seed)
  torch_manual_seed(message$seed)

  lapply(config$packages, function(x) library(x, character.only = TRUE))

  if (!is.null(config$globals)) {
    list2env(config$globals, envir = globalenv())
  }
  if (!is.null(config$init_fn)) {
    config$init_fn(message$id)
  }
  config$fetcher
}

# mizu does not carry `requires_grad`.
mizu_pack_batch <- function(x) {
  batch <- pack_batch(x)
  batch$requires_grad <- vapply(
    batch$tensors,
    function(tensor) tensor$requires_grad,
    logical(1)
  )
  batch
}

mizu_unpack_batch <- function(batch) {
  # Tensors derived from a batch do not keep its shared memory, so each tensor
  # needs storage of its own.
  tensors <- lapply(seq_along(batch$tensors), function(id) {
    tensor <- torch_clone(mizu::mizu_as_torch(batch$tensors[[id]]))
    if (batch$requires_grad[[id]]) {
      tensor$requires_grad_(TRUE)
    }
    tensor
  })
  unpack_batch(copy_views(batch$value), tensors)
}

# A view of any part of a message keeps all of it in shared memory, including
# the tensors.
copy_views <- function(x) {
  if (is.atomic(x) && !isS4(x)) {
    out <- unclass(x)[seq_along(x)]
    attributes(out) <- attributes(x)
    return(out)
  }
  map_list(x, copy_views)
}
