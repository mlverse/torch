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
#> -0.8828 -2.3696  3.2965 -1.1003  4.5867
#>   9.2144 -4.6039  5.8882 -0.5822  6.1235
#>   3.0430 -2.7573  7.6515 -2.9616  2.8261
#>   5.0987 -5.4076  2.0474 -2.8448  8.4960
#>   7.2736 -4.1694  0.4762 -3.1133  3.3435
#> 
#> (1,2,.,.) = 
#> -5.1461 -6.4838 -2.5004 -0.1371 -2.0247
#>  -1.2254 -6.6681 -1.0883 -1.2548  5.0824
#>   1.9431  8.5850  2.9264 -8.1679 -2.0643
#>  -1.9803  2.6490  5.5591 -2.2092  0.7397
#>   6.9961 -3.2695  6.3734  0.6127 -0.9896
#> 
#> (1,3,.,.) = 
#>  6.0301  2.9930 -5.5135 -7.1561 -0.3838
#>  -5.8008 -4.3634 -0.0339  2.7107 -0.1143
#>  -4.0362 -3.3031 -2.0814  2.8155  0.9168
#>   4.4978 -4.5962 -3.2806  1.6422  2.0202
#>   1.5978  3.5887 -2.5580 -0.6661  0.4514
#> 
#> (1,4,.,.) = 
#>  5.0204  4.2267 -3.2680  2.1696 -2.2824
#>  -8.0600 -2.3811  2.9134  3.7394 -5.3031
#>  -0.4172  2.7787 -0.0450  1.7310  0.1406
#>   0.2947 -2.2931 -2.8514  1.4597 -6.1781
#>  -0.3609  3.9925 -2.3453  0.8644  0.3885
#> 
#> (1,5,.,.) = 
#> -2.3871  1.1514 -3.5123 -0.4842  2.3345
#> ... [the output was truncated (use n=-1 to disable)]
#> [ CPUFloatType{1,8,5,5} ]
```
