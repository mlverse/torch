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
#>  0.5900  0.7822  0.5559 -0.6564  0.5364
#>  0.3113 -0.0000 -0.6923 -0.5659  0.5786
#> -0.1134  0.6288 -0.9737  0.0871  0.0240
#> [ CPUFloatType{3,5} ]
```
