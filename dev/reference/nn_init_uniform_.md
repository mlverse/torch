# Uniform initialization

Fills the input Tensor with values drawn from the uniform distribution

## Usage

``` r
nn_init_uniform_(tensor, a = 0, b = 1)
```

## Arguments

- tensor:

  an n-dimensional Tensor

- a:

  the lower bound of the uniform distribution

- b:

  the upper bound of the uniform distribution

## Examples

``` r
if (torch_is_installed()) {
w <- torch_empty(3, 5)
nn_init_uniform_(w)
}
#> torch_tensor
#>  0.3627  0.8351  0.0116  0.2220  0.2677
#>  0.0426  0.3007  0.9359  0.3806  0.4968
#>  0.1113  0.0184  0.5678  0.9532  0.4891
#> [ CPUFloatType{3,5} ]
```
