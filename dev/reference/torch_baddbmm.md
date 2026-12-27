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
#> -0.1152 -0.2151 -2.7453  0.1447 -1.3572
#>   1.1756  3.1791  5.7055  2.4256  1.4757
#>   0.5072  2.2390  1.6738 -0.7637 -1.1443
#> 
#> (2,.,.) = 
#> -2.3632 -0.1760 -2.2328 -0.1366  1.0440
#>  -0.3274 -0.6372  0.1807 -1.0238 -1.5511
#>   0.2627 -0.2515  0.0335  3.1414  0.8803
#> 
#> (3,.,.) = 
#>  0.7283 -0.3041 -0.2752 -3.8710  0.4190
#>   2.1909  3.9279 -1.4881  5.0961  0.9200
#>  -0.0382 -2.0130 -2.5226 -4.9562 -3.6308
#> 
#> (4,.,.) = 
#>  0.3444 -1.8906  2.7561 -1.2475 -2.5988
#>  -0.2838 -5.3723 -0.6963  2.8554  1.1842
#>   0.1359 -0.5618 -0.6992 -0.6000  0.0191
#> 
#> (5,.,.) = 
#> -1.8925 -1.2900  2.0314 -0.9046  3.9634
#>   1.2442 -2.4940 -0.3465 -2.9162 -3.4460
#>  -0.8963 -0.7791  1.9745 -0.3532  3.4908
#> 
#> (6,.,.) = 
#> -1.4229  0.7976  0.2156 -0.2233 -0.1543
#>   2.1705 -0.7912 -2.9317 -2.4975  1.7217
#>   0.7443  1.8127 -0.8394 -3.3414  2.5436
#> 
#> ... [the output was truncated (use n=-1 to disable)]
#> [ CPUFloatType{10,3,5} ]
```
