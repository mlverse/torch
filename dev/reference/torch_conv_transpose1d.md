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
#> Columns 1 to 8  -0.0200  -5.4348   1.2289  -7.8629  -6.3691  -8.7587   5.4274  -7.9072
#>    7.5103   6.0979   6.8172   0.4289   4.3826 -10.2727  -4.5418   0.7247
#>   -1.1854   9.7240  -1.0738  -3.2946 -15.3872 -14.5016   6.1463   1.0106
#>    1.9077  -5.6913   8.6207  -1.5205  -1.5877   8.5272  15.4458  15.4845
#>   -1.0405  -3.9984 -20.2277  -0.6415 -20.7279  -3.9620 -11.9676 -11.9688
#>    4.7377  -0.5294  11.9872 -16.1138  14.6069   7.7713  14.1760   9.8394
#>   -5.2455  -3.6702  -6.0869   3.5020 -18.6602   3.5681  -7.1312   7.4068
#>   -3.0925  -1.4816  -0.4995  -2.5673  -3.8823  -3.7408 -15.2483   3.7950
#>   -7.6221  -6.6962 -15.5754 -14.3671  -1.5922 -13.0613 -17.5561  13.5533
#>  -10.4934  -0.0745  -3.6936   4.9774   8.5155   3.3451 -13.1363  -8.4560
#>    4.5975   8.6547  -3.3926   2.7002  -1.1920   5.7124  -0.4305  -1.4902
#>   -2.9753   9.7361   2.5650  10.3885  -7.3694   4.7806  11.4537   1.2106
#>    5.0754   3.2298  -1.7050  -3.1362 -11.4788  -6.3548  -6.1799 -10.1676
#>   -4.6218  -5.7782 -12.8744 -11.2251   0.7881 -11.6277   9.3973   5.1012
#>  -13.7452  -7.6837  -9.9734 -11.9999 -12.5181 -11.2718 -13.2173   7.6236
#>    4.0980  -3.1484  -0.1322  -1.1956 -11.2447   3.9969  -7.6389   4.5163
#>    0.3325   6.7395   0.6619   9.0009 -11.7181  11.8469 -12.9036 -17.7328
#>   -3.4814 -11.5234 -13.4347  -2.4521  -5.9508   6.2475   6.3796  11.2454
#>   -1.4890   6.5748  -5.9474   5.8881  -0.1694   5.2459   5.0223   2.7568
#>   -1.8514  -1.8531   8.8234  15.3693  13.6482   8.3056 -10.4190 -11.4955
#>   -2.3213  -7.4389  -8.1252  -4.8699  -3.6426  -5.3705   7.6387 -11.3773
#>   -6.8882  -0.7523 -16.4002   2.8356 -28.3887   9.6243  -1.4803   9.3261
#>   -2.3279  -4.9769  -2.8653  13.9527   0.6840   2.2940  -8.9681   8.4542
#>    3.4574  -9.2934   4.4299   9.4402   6.8175  10.8519  -0.2944  -0.0671
#>   -0.1742  -2.5631  -5.3753   0.5950 -12.6764   8.3004 -11.3569   8.9255
#>    1.0593   4.0163   1.4355   3.7932   3.4689 -10.4618  -6.7725   2.6509
#>    0.2884   7.7458  -3.3231   3.1382  -4.1361   0.7621   8.6612   0.4889
#>    2.3888   6.5430   9.2140   8.5086  -2.4730  -0.6738 -16.0119   8.6243
#>    0.8533   1.5398  -1.2456   8.9380  -6.9594   3.6491 -12.0666   0.8801
#> ... [the output was truncated (use n=-1 to disable)]
#> [ CPUFloatType{20,33,54} ]
```
