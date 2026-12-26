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
#>   0.7467   0.3169  -2.6791   1.0898  -7.5670
#>   -7.1083  -6.2709   2.6736   5.1279  -1.8005
#>    0.3608  -6.3577   1.8057   1.5012  -1.4681
#>    1.9285   0.0239  -2.9815 -16.2111   4.9458
#>   -1.2274   7.0137 -10.8922  -0.0944  -4.7346
#> 
#> (1,2,.,.) = 
#>  -0.3067  -0.7385  -9.0237  -6.8622  -2.2476
#>   -2.3711  -0.8046   0.8691   3.7869  -5.1710
#>   -3.0088  -8.5555  -2.2371   6.5817  -6.2722
#>   -0.8645  -3.9347  -1.3284  17.7459   0.2401
#>    2.2521   6.5934  -1.2101   0.7610  -6.3652
#> 
#> (1,3,.,.) = 
#>  -5.0638  -1.2885   4.8802  -5.8317  -4.1129
#>   -2.3325  -6.1590  12.0976  -2.4905  -3.2545
#>    4.4627  -5.3064   2.0073  -7.6915   3.0303
#>   11.5659  -5.6143  -3.8108   2.8744   7.4610
#>    4.2188   0.1671  -3.6901   1.0705   0.9366
#> 
#> (1,4,.,.) = 
#>  -0.9963   1.6857   6.6856   2.1837   0.7146
#>   -6.7293  -3.2892  -2.6551   4.2765 -10.0094
#>   -3.9562  -1.6872  -3.9472  -2.8458   1.5068
#>    3.9175   4.5765   2.7020 -21.8270  -4.7521
#>   -4.0924   2.5845   1.7228  -6.7076   7.0523
#> 
#> (1,5,.,.) = 
#>  0.7647  0.5106 -0.9721  3.3318  1.3959
#> ... [the output was truncated (use n=-1 to disable)]
#> [ CPUFloatType{1,8,5,5} ]
```
