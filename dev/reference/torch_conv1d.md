# Conv1d

Conv1d

## Usage

``` r
torch_conv1d(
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

  input tensor of shape \\(\mbox{minibatch} , \mbox{in\\channels} ,
  iW)\\

- weight:

  filters of shape \\(\mbox{out\\channels} ,
  \frac{\mbox{in\\channels}}{\mbox{groups}} , kW)\\

- bias:

  optional bias of shape \\(\mbox{out\\channels})\\. Default: `NULL`

- stride:

  the stride of the convolving kernel. Can be a single number or a
  one-element tuple `(sW,)`. Default: 1

- padding:

  implicit paddings on both sides of the input. Can be a single number
  or a one-element tuple `(padW,)`. Default: 0

- dilation:

  the spacing between kernel elements. Can be a single number or a
  one-element tuple `(dW,)`. Default: 1

- groups:

  split input into groups, \\\mbox{in\\channels}\\ should be divisible
  by the number of groups. Default: 1

## conv1d(input, weight, bias=NULL, stride=1, padding=0, dilation=1, groups=1) -\> Tensor

Applies a 1D convolution over an input signal composed of several input
planes.

See
[`nn_conv1d()`](https://torch.mlverse.org/docs/dev/reference/nn_conv1d.md)
for details and output shape.

## Examples

``` r
if (torch_is_installed()) {

filters = torch_randn(c(33, 16, 3))
inputs = torch_randn(c(20, 16, 50))
nnf_conv1d(inputs, filters)
}
#> torch_tensor
#> (1,.,.) = 
#> Columns 1 to 8   8.9516   2.3621   1.5443  -9.9539   1.4313  -5.6405  -1.3859  -5.7249
#>    0.3309   6.3801  11.0223   2.8852   2.8548 -10.5629  -0.3331 -10.2809
#>   -0.6856   2.2322  -5.5515  -7.1361   1.4301  -9.1114   0.2029  -0.8580
#>    6.7328  -1.9264   3.9564  11.7774   6.8358   0.4776  -0.8467  -9.4782
#>   -2.2185 -12.7122  11.8749  -7.4446   8.3401   2.3397   1.5486  -2.1268
#>  -15.2560 -14.8884 -10.8937  -7.9012   0.4509  -3.4721  10.5715  -7.4383
#>   -9.6777  -9.2502   4.3356  -4.7263   1.6122   0.3411   0.9539   3.1533
#>   -5.4809   1.3287   4.2983   4.4555  -4.2214   2.3485   7.2316  -5.7926
#>   -3.7048   5.6911  -0.9434   5.1971  -2.1823  14.3450  -5.9697  -5.1817
#>    1.5570  -9.3567  -1.8617   1.8105  -3.6137   7.9797  -3.6517  -1.4230
#>    6.4926  -9.6609  -0.0797  -6.9495  -8.3468   3.0971 -10.2307  -9.2427
#>   -1.5438  -2.7863  -1.9369 -10.1460  -7.1021  -2.5706   0.8496   6.3994
#>   -5.3870  -1.7774   4.7692  -3.8981  -4.0679  10.2157   1.8698   4.3933
#>   -1.0168   7.2337  -8.1991  -2.2330   7.9300  -3.9360  -4.3479  -7.9356
#>   -2.5006   6.8121  -5.0351   5.1622  -4.8040  -0.1472   0.8983   5.4457
#>    0.0754  -7.4710  -5.9717   7.5124  -6.9085  15.6823   2.0080  -2.4441
#>    0.5625   9.1233   6.7856   7.7813   0.5674   1.1374  -2.3873  -1.9216
#>   -3.5977   5.2595  -5.4446   3.6159   7.2201   1.8831   0.8773  -5.3030
#>    4.2437  -1.5550  -1.1296   2.4859   0.0595   0.3625   6.1206   9.2630
#>   -5.1635  -1.1124  -6.3394  -9.0109   4.2375  -2.9049   0.0475  -4.0328
#>   -8.3619   0.7766   8.6131   0.0375   4.5876  -4.3574   2.7703  10.4077
#>   -4.9462  -0.1789   5.2585  -5.7198   8.9694 -14.0424   9.1984 -15.4726
#>   -5.9498  -1.1962   2.8874  -8.3673  14.1128  -7.4450   0.3058  -9.1627
#>    6.1873  -1.5720  -4.9491   6.2615  -3.2658   0.0380   1.4845   1.8687
#>   -0.2664   6.4729  -4.9881  10.1164   0.4428  11.7815   2.7784  -4.6698
#>   -1.6205  11.1822  -0.6279   2.3187  -7.7063   8.3501  -5.1807   7.6480
#>   -9.1517  13.1577  -0.6572   5.0310  -2.2137   3.0843  -7.4442   6.2783
#>   10.9110  -0.6592  -3.8568  -2.5403  -3.8643  -3.5393   9.9251   2.5023
#>   12.6072  -9.9364  -5.1966  11.3457  -9.8139   8.6607   4.5474   0.6108
#> ... [the output was truncated (use n=-1 to disable)]
#> [ CPUFloatType{20,33,48} ]
```
