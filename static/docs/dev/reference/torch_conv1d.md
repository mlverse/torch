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
#> Columns 1 to 8   0.8245  -0.1783   2.0165   9.7969  -3.0638  10.6204  -5.7375  -9.8221
#>    2.8685  -2.1084  -0.1807   1.2007   6.3970 -13.4468   8.5451  -8.9175
#>   -3.0177  -5.6611   5.2878 -11.6618  -3.4842   4.8346   0.9568  -2.4277
#>  -12.0405   1.7441   5.9542 -13.0521  -4.2194  -1.9461   3.3603   7.8961
#>   -7.6662  -1.6667  13.7539  -4.4161  -1.5383  -5.5035  -1.6830  -8.9594
#>   -3.4827   2.9167  -3.5788  -8.2844  -7.0495  -4.0537   0.6284   4.5007
#>   -1.0876   7.8816 -22.0947  -0.8010 -10.0442   9.2848  -0.7189  12.9586
#>   -9.0697  -3.6699   7.4107  -0.0277  -3.7874  15.3400   0.7683  -8.4272
#>    6.6118  15.6815  -9.4835   8.1720   6.6116  -3.6537   2.2748   6.2111
#>   -2.6680   8.3109  -2.7978  -6.6738  -1.2221  -7.6966  -8.1489   2.2451
#>   -6.8506  -0.9577   4.2420   0.6285   5.9000   1.8980   4.2632  -1.1902
#>   17.3849  -7.9649  17.4738  -0.3352  -4.7626   4.1645  -4.2194   2.0273
#>   -4.4924  -4.9839  -9.1932   7.5429  -0.5673   2.8569   9.5767   1.9055
#>   -1.6349  -6.4523   0.5789  -8.0720  -0.7982   2.4891   0.7245  -6.9954
#>  -16.1537   4.8725  -8.2857 -13.5414  14.3890 -12.1368  13.0997   9.3812
#>    8.1719   0.2874  -8.5073  15.1375   7.8989  15.5832  -1.5642   1.8630
#>   -4.0572   4.8758  -3.4894 -10.5318  -5.6689  -3.6746   2.1920   7.8626
#>    1.1983   3.0013 -12.3690   2.6367   1.1707   4.8575  -5.0577   1.0697
#>   -8.7546   1.3257  -1.0954  -2.1964   8.8693   0.0760   0.6778  -3.7666
#>   -2.3805  -5.4854   6.8855  -8.4067   2.1299  -0.9721   7.0259  -8.5497
#>   26.5927   7.0586  -6.2892   1.4345   0.2156  -0.1812   0.2197  -2.6928
#>    1.7516   0.9657  -2.0393   1.1269   3.5493  -0.9515  -3.2116  -2.3094
#>    2.8406  -6.4547  -5.6585  -5.6190  -5.0973   4.9408   0.9020  13.4959
#>   -2.3833  21.7676  -3.4759   2.3615   1.4472  -8.4925  14.1545  15.4064
#>  -11.1686  -6.7476  -0.6748  -3.2397   8.6165 -11.8589  10.0521   5.8200
#>   -1.5302   5.0404   1.8544  -1.9754   2.1079 -12.1156  -3.7580   7.5709
#>   -3.4954 -12.9777   1.5881  -2.1310  -3.0849  12.5164  -0.1882   6.6977
#>   -9.4565  14.6584 -17.5366   0.6542  -2.1111  -5.0828  16.8334  -2.8983
#>    3.1089  13.7134  -8.2536  -2.2396  -0.7696  -2.8786   7.1984   1.6427
#> ... [the output was truncated (use n=-1 to disable)]
#> [ CPUFloatType{20,33,48} ]
```
