# Normal initialization

Fills the input Tensor with values drawn from the normal distribution

## Usage

``` r
nn_init_normal_(tensor, mean = 0, std = 1)
```

## Arguments

- tensor:

  an n-dimensional Tensor

- mean:

  the mean of the normal distribution

- std:

  the standard deviation of the normal distribution

## Examples

``` r
if (torch_is_installed()) {
w <- torch_empty(3, 5)
nn_init_normal_(w)
}
#> torch_tensor
#> -1.3412 -1.7091  1.5236  0.3215  1.2155
#>  0.6071  0.0125  0.9766 -1.3551  0.0975
#>  0.4658 -0.5460  2.1194 -0.7408  0.2527
#> [ CPUFloatType{3,5} ]
```
