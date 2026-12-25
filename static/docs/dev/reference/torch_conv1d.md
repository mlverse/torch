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
#> Columns 1 to 8  13.0855  -1.1001  -7.1526  -1.5388   0.7136  -0.2447   3.0882   1.4205
#>   11.0022  -4.1553  -0.3384   0.8524  13.2447   0.5323  -6.3005  12.4418
#>   -0.7628  10.0370  -6.0130 -10.9181   7.4072  -4.8843  -2.9891   5.8575
#>    3.4394  15.9083  13.3561  -3.2223  -5.9609  -8.7833   5.9738   8.6506
#>    4.5339  -2.9895  -3.5866  -2.2486   5.4347  -6.3016  -9.0437  -8.4737
#>   -7.6558 -14.7871  -1.8125   9.2501   0.8539  -2.7842  -9.4884  -7.7121
#>   -5.4433  -4.5333  -6.5855   6.8986   5.2851  -2.6435  -4.9412  -3.6598
#>   -4.1454  -7.7222  -5.3680   7.1286  -0.3806  -1.2662   0.9434   2.8798
#>    2.6720   3.5034   5.2157  -2.0901  -4.9408   3.3844   1.8081  -2.4675
#>   -5.0897   3.6823  -2.7973   8.9977  -2.6594   1.2289   6.2255  -6.8541
#>   14.5691  -1.7243  -6.3592   6.3247  -5.3202   2.5038  -5.2146 -11.5259
#>    4.1497  -0.3878   1.8696  -4.9381   7.3882  -5.6831  -7.8127   7.0582
#>  -17.2634  10.1190   8.5698  -7.7380   3.2902  -6.6177  -0.7769  10.3815
#>   -1.5848  -0.9626   7.4185  11.9464  -3.0360  -8.6666   6.4524  12.4880
#>    2.8224   3.9889   0.2122   1.5722   2.8201  -9.8435   6.2614   4.5912
#>    8.8391  -6.6113  -6.7880  -7.6063   9.6128  18.0812  -5.4537 -11.2778
#>   -5.8494   4.1485   3.2707  -0.1329  -7.3990  -3.8481   2.2548  -2.6393
#>   -2.4149 -10.4201   0.2321  -0.5123   0.0254  -5.5795  -0.1682   4.0864
#>   -1.1865  -0.4433  11.7177  -0.2612 -10.8314   6.3238  -4.5792   1.8646
#>   -4.8474   4.3256  -1.3422  -4.5952   7.9802   5.6445   5.4458   4.8807
#>    0.2171  -2.0703   9.3302  -0.1500   1.7174   1.1643   0.6210  -8.2634
#>  -22.2962 -13.5876   2.2512  -9.3758   8.1858  -2.0925 -11.6168  14.2647
#>   -6.3061  -0.3656   4.5343  -1.1452  -5.0923  -8.8993  -0.5313   5.4128
#>    4.7895 -11.4112   8.0091  -6.0201   6.5838  13.3819  -6.6981   9.4220
#>   14.0541   2.9019   3.4167   4.1518   4.3961  -6.5877   7.3591   1.2796
#>    2.6443  -0.0867   2.7539  -3.4530   3.7570   1.9036  -8.0207  -3.1487
#>   -7.9152  12.0244   4.9179 -12.3169  -5.2331  14.4873   5.4419   3.5812
#>  -10.3407  -3.8401   3.8709   5.5879  -8.5693   2.8939  11.3387  -3.0840
#>   -4.6186  -5.1003  -1.7182  -9.9385  -1.3251   4.6430  -8.2661  -2.5865
#> ... [the output was truncated (use n=-1 to disable)]
#> [ CPUFloatType{20,33,48} ]
```
