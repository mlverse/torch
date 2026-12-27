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
#> -0.3493  0.2453 -0.7839  1.7858 -0.5489
#> -0.3798 -0.8356 -1.0180 -0.5365  0.4044
#>  1.1712 -1.8057  1.4873 -0.9114  0.1330
#> [ CPUFloatType{3,5} ]
```
