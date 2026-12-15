# Conv2d

Conv2d

## Usage

``` r
torch_conv2d(
  input,
  weight,
  bias = list(),
  stride = 1L,
  padding = 0L,
  dilation = 1L,
  groups = 1L
)
```

## Arguments

- input:

  input tensor of shape \\(\mbox{minibatch} , \mbox{in\\channels} , iH ,
  iW)\\

- weight:

  filters of shape \\(\mbox{out\\channels} ,
  \frac{\mbox{in\\channels}}{\mbox{groups}} , kH , kW)\\

- bias:

  optional bias tensor of shape \\(\mbox{out\\channels})\\. Default:
  `NULL`

- stride:

  the stride of the convolving kernel. Can be a single number or a tuple
  `(sH, sW)`. Default: 1

- padding:

  implicit paddings on both sides of the input. Can be a single number
  or a tuple `(padH, padW)`. Default: 0

- dilation:

  the spacing between kernel elements. Can be a single number or a tuple
  `(dH, dW)`. Default: 1

- groups:

  split input into groups, \\\mbox{in\\channels}\\ should be divisible
  by the number of groups. Default: 1

## conv2d(input, weight, bias=NULL, stride=1, padding=0, dilation=1, groups=1) -\> Tensor

Applies a 2D convolution over an input image composed of several input
planes.

See
[`nn_conv2d()`](https://torch.mlverse.org/docs/dev/reference/nn_conv2d.md)
for details and output shape.

## Examples

``` r
if (torch_is_installed()) {

# With square kernels and equal stride
filters = torch_randn(c(8,4,3,3))
inputs = torch_randn(c(1,4,5,5))
nnf_conv2d(inputs, filters, padding=1)
}
#> torch_tensor
#> (1,1,.,.) = 
#>   4.1588  -0.5169   2.3364   6.5037   3.9002
#>    3.6725   7.1733   8.8511  -5.8560   1.2494
#>  -11.2182  -2.2098   4.7786   4.8144   3.0512
#>    7.1272   2.3987  -4.7741   1.4010   6.7769
#>    0.9949   3.5130  -4.7457  -7.2849  -6.5786
#> 
#> (1,2,.,.) = 
#>  -6.2201  -6.5371  -5.2126  -1.9118   1.0305
#>   -1.7494  -2.1033 -11.4852  -5.1466   4.7725
#>    0.2146   5.1735   0.1001  -2.0744   4.4899
#>    0.0233   2.5766  11.7078  -9.6846  -1.2518
#>   -2.5242   1.2421   3.4145  -1.3727   0.1638
#> 
#> (1,3,.,.) = 
#>  -2.6111  -5.0078   8.3728  10.6785  10.1924
#>   -6.4102  -9.5687   5.5694  -0.8010  -0.1021
#>    5.2480  -2.8385   7.1570   0.9806   3.9042
#>   10.5305  -1.1735  -5.7195  -0.8303  -0.6217
#>    8.4220  -1.0052  -4.1668   2.6873  -5.8896
#> 
#> (1,4,.,.) = 
#>  2.3663  5.0129 -3.1828 -7.1646 -0.1141
#>  -5.6345  3.2075  4.2705  1.8364 -0.1369
#>   5.0270 -9.6218 -8.1376 -1.1084 -3.2094
#>  -1.0983 -9.3369 -3.1444  0.2297 -3.6860
#>  -1.7980 -2.5192  3.0630  0.3805 -1.3592
#> 
#> (1,5,.,.) = 
#>  -2.7033  -0.1535  -7.0166 -13.9187   0.9162
#> ... [the output was truncated (use n=-1 to disable)]
#> [ CPUFloatType{1,8,5,5} ]
```
