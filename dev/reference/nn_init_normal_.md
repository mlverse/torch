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
#>  0.5791  1.0619 -0.6025  1.3647 -0.0217
#> -1.2368 -1.7105  0.5372  1.2230  1.0092
#>  0.3448 -0.7567 -0.0886  1.5431 -1.6893
#> [ CPUFloatType{3,5} ]
```
