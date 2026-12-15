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
#>  0.5104  0.5886 -0.0695 -1.2135  1.9681
#>  0.0950 -0.7405 -0.9967  0.5591 -1.5747
#>  0.5568 -2.2308  0.4315  0.6962  1.6225
#> [ CPUFloatType{3,5} ]
```
