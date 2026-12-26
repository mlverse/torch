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
#> -1.4695 -0.3854 -1.3109  0.0974 -0.0465
#> -0.6356 -0.3675  1.4267  2.5851 -0.1742
#> -0.0607  0.3435 -1.3170 -0.3895  0.0295
#> [ CPUFloatType{3,5} ]
```
