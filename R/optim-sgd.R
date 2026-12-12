#' @include optim.R autograd.R gen-method.R
NULL

# Preserve dynamically registered methods and nonstandard tensor classes.
sgd_can_step <- local({
  grad <- Tensor$methods$grad
  add <- Tensor$methods$add_
  tensor_class <- c("torch_tensor", "R7")
  parameter_class <- c(tensor_class, "nn_parameter")
  function(groups) {
    if (!identical(Tensor$methods$grad, grad) ||
        !identical(Tensor$methods$add_, add)) return(FALSE)
    for (group in groups) {
      if (!isTRUE(group$momentum == 0) || !isTRUE(group$weight_decay == 0) ||
          is.object(group$lr) || !is.numeric(group$lr) || length(group$lr) != 1L) {
        return(FALSE)
      }
      for (x in group$params) {
        cls <- class(x)
        if (!identical(cls, parameter_class) && !identical(cls, tensor_class)) {
          return(FALSE)
        }
      }
    }
    TRUE
  }
})

#' SGD optimizer
#'
#' Implements stochastic gradient descent (optionally with momentum).
#' Nesterov momentum is based on the formula from
#' On the importance of initialization and momentum in deep learning.
#'
#' @param params (iterable): iterable of parameters to optimize or dicts defining
#'   parameter groups
#' @param lr (float): learning rate
#' @param momentum (float, optional): momentum factor (default: 0)
#' @param weight_decay (float, optional): weight decay (L2 penalty) (default: 0)
#' @param dampening (float, optional): dampening for momentum (default: 0)
#' @param nesterov (bool, optional): enables Nesterov momentum (default: FALSE)
#'
#' @section Note:
#'
#' The implementation of SGD with Momentum-Nesterov subtly differs from
#' Sutskever et. al. and implementations in some other frameworks.
#'
#' Considering the specific case of Momentum, the update can be written as
#' \deqn{
#'   \begin{array}{ll}
#' v_{t+1} & = \mu * v_{t} + g_{t+1}, \\
#' p_{t+1} & = p_{t} - \mbox{lr} * v_{t+1},
#' \end{array}
#' }
#'
#' where \eqn{p}, \eqn{g}, \eqn{v} and \eqn{\mu} denote the
#' parameters, gradient, velocity, and momentum respectively.
#'
#' This is in contrast to Sutskever et. al. and
#' other frameworks which employ an update of the form
#'
#' \deqn{
#'   \begin{array}{ll}
#' v_{t+1} & = \mu * v_{t} + \mbox{lr} * g_{t+1}, \\
#' p_{t+1} & = p_{t} - v_{t+1}.
#' \end{array}
#' }
#' The Nesterov version is analogously modified.
#'
#' @includeRmd man/rmd/optim-note.Rmd note
#'
#' @examples
#' \dontrun{
#' optimizer <- optim_sgd(model$parameters(), lr = 0.1, momentum = 0.9)
#' optimizer$zero_grad()
#' loss_fn(model(input), target)$backward()
#' optimizer$step()
#' }
#'
#' @include optim.R
#' @export
optim_sgd <- optimizer(
  "optim_sgd",
  initialize = function(params, lr = optim_required(), momentum = 0, dampening = 0,
                        weight_decay = 0, nesterov = FALSE) {
    assert_sgd_params(lr, momentum, dampening, weight_decay, nesterov)
    defaults <- list(
      lr = lr, momentum = momentum, dampening = dampening,
      weight_decay = weight_decay, nesterov = nesterov
    )

    super$initialize(params, defaults)
  },
  step = function(closure = NULL) {
    groups <- self$param_groups
    if (is.null(closure) && sgd_can_step(groups)) {
      previous <- cpp_autograd_is_enabled()
      on.exit(cpp_autograd_set_grad_mode(previous))
      cpp_autograd_set_grad_mode(FALSE)
      for (group in groups) {
        cpp_sgd_step(group$params, -group$lr)
      }
      return(NULL)
    }

    private$step_helper(closure, function(group, param, g, p) {
      weight_decay <- group$weight_decay
      momentum <- group$momentum
      dampening <- group$dampening
      nesterov <- group$nesterov

      d_p <- param$grad

      if (weight_decay != 0) {
        d_p <- d_p$add(p, alpha = weight_decay)
      }
      if (momentum != 0) {
        param_state <- self$state$get(param)
        if (is.null(param_state) || !"momentum_buffer" %in% names(param_state)) {
          buf <- torch_clone(d_p)$detach()
          self$state$set(param, list(momentum_buffer = buf))
        } else {
          buf <- param_state$momentum_buffer
          buf$mul_(momentum)$add_(d_p, alpha = 1 - dampening)
        }
        if (nesterov) {
          d_p <- d_p$add(buf, alpha = momentum)
        } else {
          d_p <- buf
        }
      }

      param$add_(d_p, alpha = -group$lr)
    })
  }
)


assert_sgd_params <- function(lr, momentum, dampening, weight_decay, nesterov) {
  if (is_optim_required(lr)) {
    value_error("Need to specify a learning rate")
  } else if (lr < 0) {
    value_error("Invalid learning rate: {lr}")
  }

  if (momentum < 0) {
    value_error("Invalid momentum value: {momentum}")
  }

  if (weight_decay < 0) {
    value_error("Invalid weight_decay value: {weight_decay}")
  }

  if (nesterov && (momentum <= 0 || dampening != 0)) {
    value_error("Nesterov momentum requires a momentum and zero dampening")
  }
}
