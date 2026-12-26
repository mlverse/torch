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
#> -2.2566  1.8629 -2.1512  0.4345  1.3198
#>   1.0231 -0.9463 -0.7968 -0.4419 -4.4793
#>  -0.2793  2.6608  3.1023 -1.3541 -0.9475
#> 
#> (2,.,.) = 
#> -1.1516 -0.2417  0.1167 -0.6991  0.8747
#>   4.4997  0.0746 -0.7583  0.0300  1.2052
#>   3.3066 -1.3887  0.8516 -1.8545  2.5863
#> 
#> (3,.,.) = 
#> -1.4784  1.4692 -1.5581  0.4894 -4.2009
#>   0.2444  0.7558  0.8724  0.1391 -1.3155
#>   3.5222 -1.6111  0.8942 -0.5695  2.8991
#> 
#> (4,.,.) = 
#>  2.3565  1.0158 -0.3141  1.8662  0.4260
#>  -1.5294  0.6444  0.0786 -1.2839  2.1195
#>  -1.6212  5.6973 -0.2068 -2.5309  1.4283
#> 
#> (5,.,.) = 
#> -2.5084  2.4566 -4.6541  0.7018 -2.2452
#>  -1.2370  0.7347 -1.6180  1.5049  2.9878
#>   4.4949  1.3524 -0.7677 -0.3275 -2.1563
#> 
#> (6,.,.) = 
#> -1.9407 -1.2413 -0.3450 -1.7171  0.9235
#>  -1.4401  4.6087  0.6420  3.1413 -3.4434
#>  -1.8495 -0.1445 -0.6211 -0.0364 -4.0406
#> 
#> ... [the output was truncated (use n=-1 to disable)]
#> [ CPUFloatType{10,3,5} ]
```
