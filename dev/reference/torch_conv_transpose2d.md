# Conv_transpose2d

Conv_transpose2d

## Usage

``` r
torch_conv_transpose2d(
  input,
  weight,
  bias = list(),
  stride = 1L,
  padding = 0L,
  output_padding = 0L,
  groups = 1L,
  dilation = 1L
)
```

## Arguments

- input:

  input tensor of shape \\(\mbox{minibatch} , \mbox{in\\channels} , iH ,
  iW)\\

- weight:

  filters of shape \\(\mbox{in\\channels} ,
  \frac{\mbox{out\\channels}}{\mbox{groups}} , kH , kW)\\

- bias:

  optional bias of shape \\(\mbox{out\\channels})\\. Default: NULL

- stride:

  the stride of the convolving kernel. Can be a single number or a tuple
  `(sH, sW)`. Default: 1

- padding:

  `dilation * (kernel_size - 1) - padding` zero-padding will be added to
  both sides of each dimension in the input. Can be a single number or a
  tuple `(padH, padW)`. Default: 0

- output_padding:

  additional size added to one side of each dimension in the output
  shape. Can be a single number or a tuple `(out_padH, out_padW)`.
  Default: 0

- groups:

  split input into groups, \\\mbox{in\\channels}\\ should be divisible
  by the number of groups. Default: 1

- dilation:

  the spacing between kernel elements. Can be a single number or a tuple
  `(dH, dW)`. Default: 1

## conv_transpose2d(input, weight, bias=NULL, stride=1, padding=0, output_padding=0, groups=1, dilation=1) -\> Tensor

Applies a 2D transposed convolution operator over an input image
composed of several input planes, sometimes also called "deconvolution".

See
[`nn_conv_transpose2d()`](https://torch.mlverse.org/docs/dev/reference/nn_conv_transpose2d.md)
for details and output shape.

## Examples

``` r
if (torch_is_installed()) {

# With square kernels and equal stride
inputs = torch_randn(c(1, 4, 5, 5))
weights = torch_randn(c(4, 8, 3, 3))
nnf_conv_transpose2d(inputs, weights, padding=1)
}
#> torch_tensor
#> (1,1,.,.) = 
#>  -0.7795   4.5460  -1.5329   7.3037   4.6076
#>    3.9006  -4.3303  -0.0216  -2.8100   6.0953
#>    2.1424   0.3522  -4.0053  -9.4900  -3.8864
#>    3.2604   1.1295   6.6084  -3.1045   0.7855
#>    9.8454  12.7806   1.6134   7.8038   3.6876
#> 
#> (1,2,.,.) = 
#>  -2.8295  -4.1258   1.5117  -0.0618  -1.1807
#>    4.3994   3.7817   7.6864   4.1477  -0.9122
#>   -7.4877   2.5134  -4.1591   3.4628   3.2659
#>    2.2454   7.8972  11.1895   0.8518  -3.3050
#>    1.0950  -1.5091  -2.9886  -2.3945   3.3548
#> 
#> (1,3,.,.) = 
#>  3.2163  9.7656 -0.3660 -3.0417 -0.7599
#>   2.9028  6.4989  3.8508  4.2339 -3.5603
#>   3.0088  3.0261 -3.5035 -4.5584 -4.5650
#>   3.9744  5.4813  0.3732  7.0854  8.6869
#>   6.1323  2.3498  4.0699 -4.0177  3.5069
#> 
#> (1,4,.,.) = 
#>  -0.9382   0.7940   3.9609   1.6631  -3.6798
#>   -5.6347  12.8665   4.7250   6.8903  -1.1342
#>    0.9761   2.5280   6.9911  10.1527   0.2640
#>   -4.6938  -1.0176  -5.8223   0.3808  -0.3766
#>  -10.4279   0.6250   9.7804  -1.1000  -1.3020
#> 
#> (1,5,.,.) = 
#>  5.3350  2.0676  5.7031 -1.2555  0.2138
#> ... [the output was truncated (use n=-1 to disable)]
#> [ CPUFloatType{1,8,5,5} ]
```
