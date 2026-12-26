# Rand

Rand

## Usage

``` r
torch_rand(
  ...,
  names = NULL,
  dtype = NULL,
  layout = NULL,
  device = NULL,
  requires_grad = FALSE
)
```

## Arguments

- ...:

  (int...) a sequence of integers defining the shape of the output
  tensor. Can be a variable number of arguments or a collection like a
  list or tuple.

- names:

  Must be `NULL`. Named tensors were removed in LibTorch 2.13; use
  integer dimension indices instead.

- dtype:

  (`torch.dtype`, optional) the desired data type of returned tensor.
  Default: if `NULL`, uses a global default (see
  `torch_set_default_tensor_type`).

- layout:

  (`torch.layout`, optional) the desired layout of returned Tensor.
  Default: `torch_strided`.

- device:

  (`torch.device`, optional) the desired device of returned tensor.
  Default: if `NULL`, uses the current device for the default tensor
  type (see `torch_set_default_tensor_type`). `device` will be the CPU
  for CPU tensor types and the current CUDA device for CUDA tensor
  types.

- requires_grad:

  (bool, optional) If autograd should record operations on the returned
  tensor. Default: `FALSE`.

## rand(\*size, out=NULL, dtype=NULL, layout=torch.strided, device=NULL, requires_grad=False) -\> Tensor

Returns a tensor filled with random numbers from a uniform distribution
on the interval \\\[0, 1)\\

The shape of the tensor is defined by the variable argument `size`.

## Examples

``` r
if (torch_is_installed()) {

torch_rand(4)
torch_rand(c(2, 3))
}
#> torch_tensor
#>  0.2768  0.1452  0.0371
#>  0.1417  0.7071  0.0465
#> [ CPUFloatType{2,3} ]
```
