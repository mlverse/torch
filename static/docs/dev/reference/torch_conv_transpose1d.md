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
#> Columns 1 to 8   0.5291  -9.3413   1.9885  10.5677  -3.0173   4.4901   6.3204   4.5158
#>    0.0321   4.4131  -7.9687   3.8549  10.9135  -9.3218 -23.0968  11.7658
#>   -2.1076   2.1980   0.6329  11.3736  -1.0970  -4.5687   5.9922  16.1497
#>    0.3323  -0.5061  -1.1381  -6.2159  -4.6005 -10.8510   1.1405  -2.7351
#>   -2.4340  -0.0791   4.8067  -0.5134   4.2059   5.3686  -5.6812   2.0002
#>   -0.2335   3.8996  -3.1788 -13.4968   4.1753   5.3063  12.9410 -12.5703
#>    4.2832   1.0889  18.2735   7.7471   3.3805   4.7616   8.5048  -3.2162
#>    0.2675  -6.4299   1.4108   7.7993 -10.7933  10.8424  -9.0754   7.5737
#>    3.2643  -0.2512  -3.5169  -1.5911  -8.7936  -9.1853 -13.5975   0.0616
#>    1.8944   0.9060  -6.2170  -0.9089   4.2034   9.1059 -14.5198  -4.5719
#>    4.0765  -0.8760  -2.3020   4.8418   8.7037  -7.2788   0.8152  -3.9960
#>    1.7599  -7.9606   2.2137  11.9121   4.1769   6.5565  -1.3344  -4.4033
#>   -1.1764  11.2950 -16.9356   0.9523   3.7586  -8.2638 -15.9140 -18.8168
#>    3.9629   2.5567  -3.6437   0.3814  -2.6572  -5.2390  -6.7450  -1.7672
#>    1.5840  -1.1611   0.5034  -7.4681  -2.0663  10.5767  -9.7034   7.2513
#>   -4.0035   8.1199  -9.7443   1.7921 -15.6266   4.3935  -1.4402   7.1216
#>   -0.5483  10.3630  -7.7538  12.9455   9.6196 -17.4814  -0.1727 -10.0970
#>    0.8807  -0.7293  10.0086   0.9778   1.5809   0.3036   3.1864  -0.0797
#>   -2.5518  -2.2461  -8.2728   1.0188 -13.0577  -5.8452   6.2738  -6.6235
#>   -1.7620  -2.7881  -0.6820 -14.2963  -8.2037   9.2420   6.9997  -6.0806
#>   -5.2863   3.3966   3.0342  -1.5324 -12.8700   4.8898  -3.6180   6.8215
#>   -1.1251  -5.5550  -0.8235  -3.3486  -7.0982  -7.9012  -1.5699   5.8707
#>   -2.1934  11.3286  -6.9050   7.0646   9.4394   6.1829  -3.9613   0.3258
#>   -0.0053   6.7350   3.8905  -5.2005   6.0858   8.3984   9.1546  -6.6622
#>    1.5730   0.5494   7.2565  -3.2809  -2.7063   3.7851  10.9724 -17.5501
#>   -0.0068  -9.3601   2.7878  -0.0714   9.5084  -7.1143   0.0677  -5.6015
#>    1.8276   0.8045  -0.2959  -2.6293   1.2617  -0.0803   6.2500   1.0882
#>    3.0376  -1.6318  -5.5900   6.3965  -7.4764  -0.1477  -3.4519  -4.5000
#>    2.3894  -9.8003   4.2216   7.5220   6.0399   6.0545  15.4072  -1.2560
#> ... [the output was truncated (use n=-1 to disable)]
#> [ CPUFloatType{20,33,54} ]
```
