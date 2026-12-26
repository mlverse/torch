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
#>  0.8527  0.1335  0.4289  0.3028 -0.1547
#>  0.5296 -0.1391  0.5438  0.0193 -0.4566
#>  0.6308 -0.5410 -0.7518  0.0333  0.5462
#> [ CPUFloatType{3,5} ]
```
