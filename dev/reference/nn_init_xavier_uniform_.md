# Xavier uniform initialization

Fills the input `Tensor` with values according to the method described
in
`Understanding the difficulty of training deep feedforward neural networks` -
Glorot, X. & Bengio, Y. (2010), using a uniform distribution.

## Usage

``` r
nn_init_xavier_uniform_(tensor, gain = 1)
```

## Arguments

- tensor:

  an n-dimensional `Tensor`

- gain:

  an optional scaling factor

## Examples

``` r
if (torch_is_installed()) {
w <- torch_empty(3, 5)
nn_init_xavier_uniform_(w)
}
#> torch_tensor
#> -0.8009 -0.1375 -0.3126 -0.8325  0.5236
#>  0.4153 -0.4493 -0.2639 -0.4267 -0.6225
#> -0.1407  0.7418 -0.4363  0.1749  0.4772
#> [ CPUFloatType{3,5} ]
```
