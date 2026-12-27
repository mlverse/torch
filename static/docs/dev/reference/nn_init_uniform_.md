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
#>  0.4849  0.2496  0.6745  0.1640  0.8666
#>  0.8565  0.3854  0.9614  0.8083  0.5058
#>  0.6679  0.5188  0.8898  0.5822  0.5683
#> [ CPUFloatType{3,5} ]
```
