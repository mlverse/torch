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
#>  -0.6275   2.2465  -3.3682  -0.0320  -2.3447
#>   -4.8648  11.1464  -0.8122  -5.7409   6.4127
#>   -4.1797  -2.2953  -7.3659   7.8830   4.6790
#>    7.1333  -1.0079 -11.7145   1.9069  -4.9106
#>   -0.2403   0.5449  -0.8718  -5.3290  -3.7988
#> 
#> (1,2,.,.) = 
#>   6.9044   9.4129   2.0287  -8.1083  -1.5230
#>  -10.4462  -7.3085  -2.7934   2.7949   3.7730
#>    1.6298   6.8717   5.9439  -6.8884  -2.7829
#>   -3.4810   5.5701   2.1512  -8.9558   0.5346
#>   -1.0712  -7.9159   5.8070   7.1019  -0.4412
#> 
#> (1,3,.,.) = 
#>  -8.7262  -2.4573  -4.3985  -0.0578   2.9153
#>    8.5610   3.3527 -10.3131   7.9082  -3.6274
#>   -5.4253   7.1783  12.7147   1.9181  -1.8085
#>    2.8398   6.6937  -6.6397   4.5576   0.6426
#>   -1.6058   1.6152   0.5266  -0.5576   2.1484
#> 
#> (1,4,.,.) = 
#> -0.2013 -4.9132 -2.4566  2.0597  0.8613
#>  -3.8995 -6.2494  4.8506  1.7229 -3.5219
#>  -6.3319  4.1379 -0.5027  0.1535  3.3456
#>   3.1228 -4.2230  3.6306 -0.9271 -2.4113
#>   2.9089  3.3818 -3.2622  3.1617  2.0746
#> 
#> (1,5,.,.) = 
#> -8.4558  6.0810 -5.7834 -1.6864  1.4617
#> ... [the output was truncated (use n=-1 to disable)]
#> [ CPUFloatType{1,8,5,5} ]
```
