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
#>  0.0293 -0.2809 -0.0591 -0.8561 -0.6187
#>  0.0710 -0.4806  0.5226  0.7266 -0.5116
#>  0.4948  0.8013 -0.8089 -0.0559 -0.5910
#> [ CPUFloatType{3,5} ]
```
