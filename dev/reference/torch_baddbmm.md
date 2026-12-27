# Baddbmm

Baddbmm

## Usage

``` r
torch_baddbmm(self, batch1, batch2, out_dtype, beta = 1L, alpha = 1L)
```

## Arguments

- self:

  (Tensor) the tensor to be added

- batch1:

  (Tensor) the first batch of matrices to be multiplied

- batch2:

  (Tensor) the second batch of matrices to be multiplied

- out_dtype:

  (torch_dtype, optional) the output dtype

- beta:

  (Number, optional) multiplier for `input` (\\\beta\\)

- alpha:

  (Number, optional) multiplier for \\\mbox{batch1} \mathbin{@}
  \mbox{batch2}\\ (\\\alpha\\)

## baddbmm(input, batch1, batch2, \*, beta=1, alpha=1, out=NULL) -\> Tensor

Performs a batch matrix-matrix product of matrices in `batch1` and
`batch2`. `input` is added to the final result.

`batch1` and `batch2` must be 3-D tensors each containing the same
number of matrices.

If `batch1` is a \\(b \times n \times m)\\ tensor, `batch2` is a \\(b
\times m \times p)\\ tensor, then `input` must be broadcastable with a
\\(b \times n \times p)\\ tensor and `out` will be a \\(b \times n
\times p)\\ tensor. Both `alpha` and `beta` mean the same as the scaling
factors used in `torch_addbmm`.

\$\$ \mbox{out}\_i = \beta\\ \mbox{input}\_i + \alpha\\
(\mbox{batch1}\_i \mathbin{@} \mbox{batch2}\_i) \$\$ For inputs of type
`FloatTensor` or `DoubleTensor`, arguments `beta` and `alpha` must be
real numbers, otherwise they should be integers.

## Examples

``` r
if (torch_is_installed()) {

M = torch_randn(c(10, 3, 5))
batch1 = torch_randn(c(10, 3, 4))
batch2 = torch_randn(c(10, 4, 5))
torch_baddbmm(M, batch1, batch2)
}
#> torch_tensor
#> (1,.,.) = 
#>  3.0537 -0.9492 -6.2448  3.5233 -2.6636
#>  -0.8817 -1.1086  0.1586  0.0854  0.4018
#>   0.1940  1.4442  1.9012  3.0796 -1.1447
#> 
#> (2,.,.) = 
#>  3.8687 -2.2633  0.4748 -4.5316 -1.7091
#>  -4.5986 -0.6950 -5.1061  4.1786 -2.8521
#>  -0.0906  4.5584 -0.7074 -2.5870  5.9995
#> 
#> (3,.,.) = 
#> -0.5382 -0.2882  0.3559  0.8920  0.6874
#>  -0.3010  2.2260 -5.3239 -2.4572  0.0263
#>   1.4510 -3.1890 -0.9915 -2.2341 -0.6394
#> 
#> (4,.,.) = 
#> -1.1459 -2.7652  0.7344  3.5119  0.9316
#>  -3.8473  1.6106  0.6833 -0.6455 -1.9887
#>  -2.2894  4.2377  2.3451 -1.9877  1.6071
#> 
#> (5,.,.) = 
#> -4.0047  1.1417 -2.7437 -0.3211 -1.9564
#>  -0.5687 -0.6805 -2.3780 -2.4428  0.8079
#>  -1.0366  0.9838  0.2191 -1.0638  0.1509
#> 
#> (6,.,.) = 
#> -0.3678 -0.3214 -2.0729 -1.7118 -2.5852
#>  -2.7899  1.3473 -4.0108 -5.5205 -2.1486
#>   1.6817  0.4516  0.3148  1.9549 -2.1360
#> 
#> ... [the output was truncated (use n=-1 to disable)]
#> [ CPUFloatType{10,3,5} ]
```
