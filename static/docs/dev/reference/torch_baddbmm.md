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
#> -3.7391 -0.2729  0.1070  0.7636  2.7706
#>   3.5926  0.8937  4.3679  3.8661  0.8426
#>   4.9687  2.4663  5.4584  4.9705 -2.0306
#> 
#> (2,.,.) = 
#> -1.1079 -2.7560  0.1190 -1.7313 -0.2664
#>  -3.8742 -5.5578 -3.8416 -1.0669  2.2280
#>   1.6832  1.5663  1.2217  0.8833 -0.0751
#> 
#> (3,.,.) = 
#>  1.5817  1.5170 -1.2740  2.1070  2.1467
#>   0.6082 -1.1057 -3.0290  0.0201 -0.2536
#>  -0.0206  0.8470  1.6631 -0.8035 -0.0170
#> 
#> (4,.,.) = 
#>  1.5431 -1.5896 -1.2638  0.1113 -0.8688
#>  -0.0503  0.6333 -1.0916 -0.3419 -1.8723
#>  -0.3584  0.2575  1.0589  0.6589  1.9573
#> 
#> (5,.,.) = 
#>  0.4307 -0.9023 -1.2280  1.2981 -3.1478
#>  -0.3396  0.4397 -0.3921 -0.4102 -0.0881
#>   1.0378  0.5561 -3.2349 -0.9275 -5.1136
#> 
#> (6,.,.) = 
#>  2.3258 -0.5278 -0.9219 -0.5522 -1.6543
#>  -2.4719  1.5699  3.0767 -1.3803  5.1625
#>  -1.7334 -1.8958 -2.4709 -4.1238  0.0160
#> 
#> ... [the output was truncated (use n=-1 to disable)]
#> [ CPUFloatType{10,3,5} ]
```
