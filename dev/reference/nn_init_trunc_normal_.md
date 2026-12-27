# Truncated normal initialization

Fills the input Tensor with values drawn from a truncated normal
distribution.

## Usage

``` r
nn_init_trunc_normal_(tensor, mean = 0, std = 1, a = -2, b = 2)
```

## Arguments

- tensor:

  an n-dimensional Tensor

- mean:

  the mean of the normal distribution

- std:

  the standard deviation of the normal distribution

- a:

  the minimum cutoff value

- b:

  the maximum cutoff value

## Examples

``` r
if (torch_is_installed()) {
w <- torch_empty(3, 5)
nn_init_trunc_normal_(w)
}
#> torch_tensor
#>  0.4752  0.8147 -1.0259 -0.5801 -0.4646
#> -1.1948 -1.3124 -0.3389  0.8806 -0.8055
#> -1.0198 -0.2456  1.0167  0.4758 -0.2509
#> [ CPUFloatType{3,5} ]
```
