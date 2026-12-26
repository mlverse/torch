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
#> Columns 1 to 8   1.5941  -7.8482  -9.6151   1.6435   6.1629  -3.0732  11.0068   4.8740
#>   -1.0867  -9.0333   6.4200   2.1922   5.6255  11.7271  -4.7627 -14.3749
#>    2.6360   7.7478  13.5632   9.3952  -8.3394   8.8816  15.7408 -12.7861
#>    0.4849   3.6231  -7.7055   0.3664  -0.6825  -5.1307  -5.5385   0.7376
#>   -0.5488   0.2716  -3.1961   1.8338  14.7948   2.4918  -4.2934  -0.4791
#>    0.1736   4.1777   3.3290   4.0467  15.7803  17.1841   9.0499   6.3385
#>    5.0163   0.5674   4.9174  -7.7997 -11.0466  14.6168  17.0616 -15.0126
#>    5.7543  -1.3304  -9.1733  13.4794  15.7545   8.2788  -2.2640 -14.9688
#>   -1.3935   1.5280  -2.0149 -23.1358  -1.1175   0.0505   0.8191   5.4228
#>    4.4303  -0.9704 -10.6761 -11.4813   8.1131  15.6581  13.3402  10.3230
#>    4.6670   6.1018  -9.3360   2.8222  -5.7061  -0.3146 -21.0662  -7.1520
#>   -2.7815   3.6149  -9.6711  10.0249   9.1387  -5.2369   6.8903  -1.1897
#>    5.5299 -14.1238   2.0131   3.1814  -3.3300  17.1555  13.7727 -16.4226
#>    1.2911  -1.3499  10.0744  -2.8971 -16.4121   6.3490  -3.6237  -2.1093
#>    1.5116   6.5076  -1.3968  -1.6251 -17.0929  -8.5246  18.2586  -1.2223
#>   -5.7814   1.7582   6.9354  10.1887 -16.5673  11.8449   0.5462   2.3430
#>   -1.1253  -2.1157  -1.9402   1.8705  15.5645   5.4967  15.4505 -23.5947
#>    2.4282   5.1278   3.4551   5.6674   6.2404  -1.8822  -6.5931   3.7474
#>    3.0299  -7.1437  -1.6995   8.7319  18.3538   4.6373   6.3255   8.8752
#>    0.0210  -5.1734  -0.0478   3.2136   8.6740  14.0674  11.7069 -18.4336
#>    2.3896   1.3232  -7.8866  15.6537   1.6918  -4.6088   1.5415  -9.1063
#>   -1.9265   8.0477  -3.6684  -2.5619   4.9585 -17.6466  -2.0682   3.9176
#>   -0.1810   4.8085   6.7240  -5.8385  -4.5638 -11.8968   0.3799   1.3805
#>   -1.5474  -5.3773   5.9509   2.9532 -12.7635  -2.5162  14.0975   2.4008
#>   -1.3431  -3.5412  10.3048  -7.0182 -18.8289   6.8191 -11.9211  -2.3362
#>    2.0819  -1.7311 -17.1010   1.0921  11.3941  -3.8990  15.5989  -4.1176
#>    1.9258   5.0842   8.0596   1.5125  -3.2844  -5.3107   7.2852 -12.3890
#>   -0.9634  -0.7750   6.5507   3.6543  -5.7697   3.3547  -1.3482  -2.0176
#>   -2.8656   5.7868  14.0456 -10.3060  -8.5487   6.6522  -0.9517  -1.1110
#> ... [the output was truncated (use n=-1 to disable)]
#> [ CPUFloatType{20,33,54} ]
```
