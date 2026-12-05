test_that("legacy QR preserves reduced and complete rectangular decompositions", {
  tall <- torch_tensor(matrix(c(1, 2, 4, 3, 5, 7), nrow = 3), dtype = torch_float64())

  for (input in list(tall, tall$t())) {
    for (some in c(TRUE, FALSE)) {
      rows <- input$size(1)
      cols <- input$size(2)
      k <- if (some) min(rows, cols) else rows
      result <- torch_qr(input, some = some)
      method_result <- input$qr(some = some)

      expect_length(result, 2)
      expect_tensor_shape(result[[1]], c(rows, k))
      expect_tensor_shape(result[[2]], c(k, cols))
      expect_equal_to_tensor(result[[1]]$matmul(result[[2]]), input, tolerance = 1e-10)
      expect_equal_to_tensor(
        result[[1]]$t()$matmul(result[[1]]),
        torch_eye(k, dtype = torch_float64()),
        tolerance = 1e-10
      )
      expect_equal_to_tensor(method_result[[1]], result[[1]], tolerance = 1e-10)
      expect_equal_to_tensor(method_result[[2]], result[[2]], tolerance = 1e-10)

      Q <- torch_empty(rows, k, dtype = torch_float64())
      R <- torch_empty(k, cols, dtype = torch_float64())
      q_ptr <- Q$storage()$data_ptr()
      r_ptr <- R$storage()$data_ptr()
      out_result <- torch_qr_out(Q, R, input, some = some)
      expect_equal(Q$storage()$data_ptr(), q_ptr)
      expect_equal(R$storage()$data_ptr(), r_ptr)
      expect_equal(out_result[[1]]$storage()$data_ptr(), q_ptr)
      expect_equal(out_result[[2]]$storage()$data_ptr(), r_ptr)
      expect_equal_to_tensor(Q, result[[1]], tolerance = 1e-10)
      expect_equal_to_tensor(R, result[[2]], tolerance = 1e-10)
    }
  }
})

test_that("legacy Cholesky preserves upper, lower, tensor methods and out storage", {
  input <- torch_tensor(matrix(c(4, 2, 2, 5), nrow = 2), dtype = torch_float64())

  for (upper in c(FALSE, TRUE)) {
    result <- torch_cholesky(input, upper = upper)
    expect_equal_to_tensor(input$cholesky(upper = upper), result)
    reconstructed <- if (upper) result$t()$matmul(result) else result$matmul(result$t())
    triangular <- if (upper) torch_triu(result) else torch_tril(result)
    expect_equal_to_tensor(reconstructed, input, tolerance = 1e-10)
    expect_equal_to_tensor(result, triangular)

    out <- torch_empty_like(input)
    out_ptr <- out$storage()$data_ptr()
    out_result <- torch_cholesky_out(out, input, upper = upper)
    expect_equal(out$storage()$data_ptr(), out_ptr)
    expect_equal(out_result$storage()$data_ptr(), out_ptr)
    expect_equal_to_tensor(out, result)
  }
})

test_that("orthogonal initialization still uses a supported QR implementation", {
  for (shape in list(c(4, 2), c(2, 4))) {
    weight <- torch_empty(shape)
    nn_init_orthogonal_(weight, gain = 2)
    gram <- if (shape[1] >= shape[2]) {
      weight$t()$matmul(weight)
    } else {
      weight$matmul(weight$t())
    }
    expect_equal_to_tensor(gram, 4 * torch_eye(min(shape)), tolerance = 1e-5)
  }
})
