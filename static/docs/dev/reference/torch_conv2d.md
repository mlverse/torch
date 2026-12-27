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
#>  -3.2852  -5.8007  -4.2142   3.5952  -1.4172
#>    6.1074   3.6483   9.7272 -10.4629  -1.7183
#>    9.0441  -2.6823  -3.0449  -1.7423   0.0583
#>    1.3345   8.6264  -1.5493  -6.4843  -1.8201
#>   -2.6790   1.6407   1.3333  -2.2128   0.3856
#> 
#> (1,2,.,.) = 
#>  -4.2738  -5.0300  -4.3430   0.5265   4.7500
#>   -5.5196  -3.6164   4.2906  13.8298  -1.2049
#>    6.7795   3.4220 -10.3739   6.0579  -1.9170
#>   17.8888 -11.3476  -5.4606  -4.7585  -2.5651
#>    2.1950  -1.9006  -0.1934 -10.3567  -2.8723
#> 
#> (1,3,.,.) = 
#>  -1.3209  -7.4161  -1.5812  -4.2212  -4.2356
#>    4.8266   3.2371  -0.9073   0.3575   4.0716
#>    9.2179  -1.0667   5.0528  -4.7799  -3.1709
#>  -10.6394   3.3907  -8.7788  -6.5667  -2.3472
#>   -1.1596  -0.6617   5.3213   7.2119  -1.4637
#> 
#> (1,4,.,.) = 
#>  1.3646  0.7378  4.9946  6.8867 -2.2058
#>  -4.4625 -3.4792 -0.0816  3.8847 -2.9932
#>   3.1373 -4.3005 -6.5077  5.7516  2.4349
#>   2.5294 -0.5711 -4.7201 -6.6087  6.8821
#>   3.3632 -0.9592 -3.7348  3.8753  4.9368
#> 
#> (1,5,.,.) = 
#>  -2.9930  -4.9809  -2.4580   1.8201  -4.0180
#> ... [the output was truncated (use n=-1 to disable)]
#> [ CPUFloatType{1,8,5,5} ]
```
