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
#> Columns 1 to 8 -11.0393   2.3700   5.5785 -11.6744  -4.2947  12.5976  -6.0823  12.9042
#>    1.5564   0.7789   0.8848  -6.7250   0.7191  -6.4265  14.3796   3.8140
#>    3.9892  -4.5042  -1.5118  -2.7932   6.3354  -7.0880  -3.7192  -6.1548
#>   -9.0917  -0.0877   1.0966   1.4526   5.3112   3.1010   2.1031  -1.1281
#>   -2.1695  -8.0323  -6.1856   4.0853   0.7705   1.6152   2.3706   9.4971
#>    0.5306   4.3974   0.0319  -1.0645   5.8180   3.1138  -0.8440  10.5777
#>    8.0931  10.6519  11.2522   5.5191 -13.5068  -3.3079   6.8261   0.7104
#>   -0.0681   9.4588  -3.6630  -5.9038  -0.0692  10.0581  -0.7123  -1.5768
#>    1.2721  -0.0250   0.8556   6.2782  -4.7565  -1.2904  -5.5336  -4.4740
#>   -9.6431  -1.4972   1.0420  -7.5545  -2.8610 -15.2569   1.0323   5.5573
#>   -3.4264  -1.0277  -2.0788   7.6693  -0.6816  -2.1622   4.1833 -14.0335
#>    8.4806   1.2699   1.9334 -10.2013  -6.5849   0.2716 -13.0601  -2.5913
#>   -3.2644   8.0774  -7.0415   2.0510   1.8114   0.8126  -3.5178 -19.8515
#>   -0.1592   3.5768  -5.6935   2.3237   0.4046   0.5157   9.4551   1.5893
#>    4.5593  -3.0483   2.8885  -7.3155   3.7265   0.3769   1.3498  -2.0971
#>    2.3603  -1.6816   4.8368   6.5950  -1.0724   5.9071  -4.7528   8.2158
#>   -3.6881  -7.6604  -1.9577   9.5683  -1.4342 -10.6708  -1.0001 -11.0153
#>    4.1608   7.4890   5.8663   2.5353  -6.3456  -0.5911   1.3097  -4.2151
#>   -7.6753  -2.8210   5.6565  12.1800  -8.7106   4.1370  -2.0952  -9.3468
#>   11.2320   0.8670  13.5404   3.5102   5.2072  -3.7122 -17.2282  -3.7922
#>   -0.9091   6.5606  -1.7500  -1.4095   0.7272  12.8408   6.0120  -4.1566
#>   -5.2944   6.2024  -4.3329  -2.6634   3.4919   7.3222   5.2156  11.8465
#>   -0.3173  -1.6667  -7.0287   0.1222  12.8445   7.3527  -0.6832  -6.8783
#>   -5.6464 -13.8467  -8.1634   2.7751   3.7032   8.1286  -8.0877   5.1614
#>   -3.7804   4.1779  -5.1263  -0.1986   8.5507  -2.6267   3.1885   0.1892
#>    2.7760   8.3186   0.7885   7.0758  -0.2495  -1.3554   1.6803   3.6639
#>   10.1549   1.7266 -11.5312   8.0565  11.9119  10.6765   6.7151   8.1141
#>   -2.1400   2.2027  -1.5201   2.9683   2.1450  -8.0195   5.1101   0.0514
#>    4.7950  -0.3340  -7.7134  -0.1341   3.8247  -4.6698   8.9313  -1.6388
#> ... [the output was truncated (use n=-1 to disable)]
#> [ CPUFloatType{20,33,48} ]
```
