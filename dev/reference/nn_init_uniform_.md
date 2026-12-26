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
#>  0.9574  0.8715  0.0345  0.3900  0.5797
#>  0.1690  0.7381  0.5042  0.1775  0.4917
#>  0.1250  0.6041  0.5444  0.1402  0.2817
#> [ CPUFloatType{3,5} ]
```
