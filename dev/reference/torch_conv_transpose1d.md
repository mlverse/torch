# Conv_transpose1d

Conv_transpose1d

## Usage

``` r
torch_conv_transpose1d(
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

  input tensor of shape \\(\mbox{minibatch} , \mbox{in\\channels} ,
  iW)\\

- weight:

  filters of shape \\(\mbox{in\\channels} ,
  \frac{\mbox{out\\channels}}{\mbox{groups}} , kW)\\

- bias:

  optional bias of shape \\(\mbox{out\\channels})\\. Default: NULL

- stride:

  the stride of the convolving kernel. Can be a single number or a tuple
  `(sW,)`. Default: 1

- padding:

  `dilation * (kernel_size - 1) - padding` zero-padding will be added to
  both sides of each dimension in the input. Can be a single number or a
  tuple `(padW,)`. Default: 0

- output_padding:

  additional size added to one side of each dimension in the output
  shape. Can be a single number or a tuple `(out_padW)`. Default: 0

- groups:

  split input into groups, \\\mbox{in\\channels}\\ should be divisible
  by the number of groups. Default: 1

- dilation:

  the spacing between kernel elements. Can be a single number or a tuple
  `(dW,)`. Default: 1

## conv_transpose1d(input, weight, bias=NULL, stride=1, padding=0, output_padding=0, groups=1, dilation=1) -\> Tensor

Applies a 1D transposed convolution operator over an input signal
composed of several input planes, sometimes also called "deconvolution".

See
[`nn_conv_transpose1d()`](https://torch.mlverse.org/docs/dev/reference/nn_conv_transpose1d.md)
for details and output shape.

## Examples

``` r
if (torch_is_installed()) {

inputs = torch_randn(c(20, 16, 50))
weights = torch_randn(c(16, 33, 5))
nnf_conv_transpose1d(inputs, weights)
}
#> torch_tensor
#> (1,.,.) = 
#> Columns 1 to 8  -3.0283  -8.8062   2.6005   9.1077 -17.6326   8.4631  15.6217 -11.6795
#>   -3.4078  -1.2121   6.6376  -2.0198   5.9299  -3.6031 -15.0838   9.4105
#>    2.5770   1.0645   1.2474   9.6992 -11.7516   2.6997   2.6726 -19.9047
#>    5.0486  -2.7920  -0.8788   5.3982   8.7775   0.6804 -12.2224   4.5647
#>    4.5818  -3.5907   6.8761   1.5365  -6.4302  -1.9756  -3.4772  -1.6299
#>    0.0303   3.5716   2.4627   6.7807  11.5432  -7.5220  16.3822  15.1866
#>    4.3895  -4.4305 -10.7897   6.6735   3.5680  -8.3050 -17.5681   4.1917
#>    0.8625   5.2350  -7.7781  -8.4464   2.0239  -0.8689  -5.9866  15.0387
#>    2.4273  -2.9910  16.6218  -1.0140   1.7955  -0.8061  -8.1404  -4.3637
#>    1.6515  -0.1282  -8.9615   0.0792   6.8300  -2.5675 -11.8980  19.8614
#>   -4.3160 -10.7382   8.9087  -9.0769   7.9101   7.4755   4.6910  -7.1177
#>    0.6521   0.7596  -1.7222  16.1487   0.3822  -3.8348  -7.2720   4.8933
#>    4.2132   1.4735 -12.6961  -0.7832   5.4609  16.8531   4.2655   4.3263
#>   -1.9894   6.0471   6.2764  -5.9681  -8.7432   6.4174   4.1866 -11.4518
#>   -2.1580  -4.2559 -10.9249   8.5239  20.1599   2.6398   3.3425  -8.0599
#>    2.9188  -6.0622   6.9697   6.8292  -7.3422   9.5327   4.6431  -2.6324
#>    1.4195   4.1390  -1.1607   2.0787  12.6866   9.0531  -8.5234  -1.1853
#>   -0.8746   5.5610   8.7103 -10.9285  -3.1259  14.4978  -6.6715 -20.2035
#>    0.6264  -3.6299  16.0459 -16.9716   3.3148  13.3288 -10.0347  13.8552
#>    9.0459  -7.0512  -0.0288  13.4950  -5.7236   1.2316   4.8846  -3.6730
#>    0.3674  -1.1696   0.0976 -11.2315  -2.5572  14.7043  -4.3640   9.0224
#>    1.0964   3.1080   4.3959   3.1174   1.5061  -4.6369  -6.7513  11.7904
#>   -1.3700  -3.3760  -3.9624   7.8548 -13.0710  11.1421   4.4353 -11.9121
#>   -2.4581   1.0169  -0.5697  -8.4417   0.1546   5.7742  17.0936   3.0447
#>   -2.8934  -1.0634   3.4505  -2.5123  18.7373   2.7329   3.4305   5.9671
#>   -0.0574  -0.6834   1.4404 -18.9408 -12.7690   8.5116  -1.8674  -5.1719
#>    6.3953  -2.7719   9.8750  -4.1864 -11.1470   3.6798  -5.0547   8.6630
#>   -0.8568   1.8324  -2.7093 -10.5338   5.0767  -0.1171  -2.3795   6.2942
#>    2.0076   4.8161   1.8753   5.8987  -4.2472  -9.5487   2.3008   1.4945
#> ... [the output was truncated (use n=-1 to disable)]
#> [ CPUFloatType{20,33,54} ]
```
