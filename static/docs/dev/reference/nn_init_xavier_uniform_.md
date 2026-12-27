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
#> -0.5650  0.2851 -0.6186 -0.4711  0.0703
#> -0.0080 -0.5487  0.7213  0.0481 -0.5885
#>  0.1213 -0.5804  0.7909 -0.2656  0.1929
#> [ CPUFloatType{3,5} ]
```
