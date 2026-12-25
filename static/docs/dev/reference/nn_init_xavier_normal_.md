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
#>  0.3489 -0.3065  0.2626 -0.0964 -0.2494
#> -0.6365  0.2230  0.3111  0.2803 -1.4813
#>  0.4451 -0.2764  0.6088  0.7500 -0.5871
#> [ CPUFloatType{3,5} ]
```
