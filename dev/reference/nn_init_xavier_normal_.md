# Xavier normal initialization

Fills the input `Tensor` with values according to the method described
in
`Understanding the difficulty of training deep feedforward neural networks` -
Glorot, X. & Bengio, Y. (2010), using a normal distribution.

## Usage

``` r
nn_init_xavier_normal_(tensor, gain = 1)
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
nn_init_xavier_normal_(w)
}
#> torch_tensor
#>  0.1464  0.5346  0.4948  0.1446 -0.1802
#>  0.1388 -0.4596  0.3327  0.1051 -0.5636
#> -0.2260 -0.0633  0.2757 -0.0715 -0.6049
#> [ CPUFloatType{3,5} ]
```
