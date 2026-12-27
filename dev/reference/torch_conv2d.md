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
#>   1.1882  -1.6507   1.2729   0.3945  -2.6304
#>    0.2769  -2.9337  -1.8738   2.7177   4.3071
#>   -3.7195  -3.4092  -2.6297  -0.7972  -4.6691
#>    3.8359  -5.8238  -3.3584 -18.7555 -10.0806
#>    5.5797  -6.2317   8.0806   0.4769  -0.5557
#> 
#> (1,2,.,.) = 
#>   0.9972  -2.8261   6.0198  -0.3533   0.8022
#>    5.7538   3.1138  -5.6071  -4.9392   4.5972
#>   -3.9773   3.9828  -4.8767 -19.3312   4.2425
#>    1.9910   5.5055   1.8857  -0.5125  -2.6484
#>    1.6073   1.1021   1.3894  -2.9110  -7.0300
#> 
#> (1,3,.,.) = 
#>  -5.7831  -3.3794   3.5189   3.0991   4.2803
#>   -1.8246   4.3681  -2.1166  10.0370   0.0667
#>    9.7991   1.9932  -1.1113 -11.7219  -3.8081
#>    9.0285  -1.9669   2.1056   4.5673   1.1006
#>    1.9164   3.5789   4.1753  11.0269   4.2028
#> 
#> (1,4,.,.) = 
#>  3.3174 -5.6130  2.0928 -4.4079 -1.3939
#>  -2.3936 -4.7029 -6.5546  5.8810 -4.6664
#>  -3.9991 -0.8742  4.3763 -6.8822 -8.0996
#>   6.1848  7.0619  9.0256  8.6384 -5.3472
#>   1.7799  4.7955 -1.3272  8.7596  3.3941
#> 
#> (1,5,.,.) = 
#>   1.7547  -5.4653   3.3042  -2.4479   3.8775
#> ... [the output was truncated (use n=-1 to disable)]
#> [ CPUFloatType{1,8,5,5} ]
```
