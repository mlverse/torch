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
#> -1.3428  3.4516  6.1940 -0.9867  1.5091
#>   7.1067 -1.4101 -9.5150  7.7041  0.2744
#>  -4.0865  8.4065 -2.4223 -0.5466 -0.1996
#>   0.7050  3.7727 -8.6061  7.1802 -2.6148
#>  -8.1766 -3.1623 -0.4637  6.7686  3.4800
#> 
#> (1,2,.,.) = 
#>   0.0322  -2.6457  -0.8221   8.2281   5.0364
#>    1.0131   6.5008  10.3463  -8.6437   3.1538
#>   -2.6732   2.1039  -2.5091   2.7977  -0.7795
#>   -3.5478   2.9393   4.2238  -3.1911   0.7115
#>    3.7392  -8.8987   0.9493   0.7096  -0.7104
#> 
#> (1,3,.,.) = 
#>  3.6654  2.3988  6.5142 -0.9508  1.3340
#>   1.1522  4.3258  6.9877 -5.0424  1.3524
#>  -8.2195  0.7019 -2.1793 -8.6349  0.4739
#>   3.9065 -2.9202  2.0110 -4.6113  0.2393
#>   0.0706 -2.3545  8.3149  9.2471 -2.9427
#> 
#> (1,4,.,.) = 
#>   1.8408   2.6370   1.3660   0.9041   1.8375
#>    2.5804   3.5454   2.0659   4.0642   2.3314
#>    2.9740  -1.5369  -5.0482  -1.7008  -3.1522
#>   -3.3728   1.3923  -1.8830  -9.3766   2.2011
#>   -2.9613   0.3825  14.2681   1.3617  -1.4027
#> 
#> (1,5,.,.) = 
#>   2.3952  -2.0486  -3.4594   2.7673  -8.0825
#> ... [the output was truncated (use n=-1 to disable)]
#> [ CPUFloatType{1,8,5,5} ]
```
