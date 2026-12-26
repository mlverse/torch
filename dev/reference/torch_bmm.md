# Bmm

Bmm

## Usage

``` r
torch_bmm(self, mat2, out_dtype)
```

## Arguments

- self:

  (Tensor) the first batch of matrices to be multiplied

- mat2:

  (Tensor) the second batch of matrices to be multiplied

- out_dtype:

  (torch_dtype, optional) the output dtype

## Note

This function does not broadcast . For broadcasting matrix products, see
[`torch_matmul`](https://torch.mlverse.org/docs/dev/reference/torch_matmul.md).

## bmm(input, mat2, out=NULL) -\> Tensor

Performs a batch matrix-matrix product of matrices stored in `input` and
`mat2`.

`input` and `mat2` must be 3-D tensors each containing the same number
of matrices.

If `input` is a \\(b \times n \times m)\\ tensor, `mat2` is a \\(b
\times m \times p)\\ tensor, `out` will be a \\(b \times n \times p)\\
tensor.

\$\$ \mbox{out}\_i = \mbox{input}\_i \mathbin{@} \mbox{mat2}\_i \$\$

## Examples

``` r
if (torch_is_installed()) {

input = torch_randn(c(10, 3, 4))
mat2 = torch_randn(c(10, 4, 5))
res = torch_bmm(input, mat2)
res
}
#> torch_tensor
#> (1,.,.) = 
#>  0.2057  1.7916  0.5993  0.4936  2.0639
#>  -0.9073 -2.3697 -0.6224 -0.6158 -2.4895
#>  -0.5308  2.1953  0.6803  0.5235 -0.8613
#> 
#> (2,.,.) = 
#> -7.2464 -2.3736  1.4310  1.5616  7.2567
#>   4.0129  1.3020 -2.2112  0.0102 -3.3034
#>  -2.0276 -1.9526 -0.9993  0.9731 -0.3127
#> 
#> (3,.,.) = 
#>  1.4930  0.8404 -1.7831  1.3365 -1.0926
#>  -1.3732 -1.9833 -0.9148  0.1893  3.7350
#>   2.4850  0.4942  2.1271  5.0889  3.0861
#> 
#> (4,.,.) = 
#>  0.7206 -0.3154 -1.8118 -1.8230 -0.3592
#>   0.0843 -1.1540 -0.0858 -1.6303 -0.4818
#>  -0.3472 -0.5535  1.3697  3.2067  1.6230
#> 
#> (5,.,.) = 
#>  6.6567 -0.5511 -4.1232  2.4458 -4.4751
#>  -0.4931  0.0879  2.6143 -0.9815  0.5558
#>  -0.3111  0.7120 -1.9791 -3.3451  1.4580
#> 
#> (6,.,.) = 
#>  0.3296  2.4052  0.2951 -0.8254 -0.2960
#>  -0.0010 -2.1472 -0.4165  0.3375  1.0160
#>  -0.8486  3.7821  2.2535  0.1682 -1.2910
#> 
#> ... [the output was truncated (use n=-1 to disable)]
#> [ CPUFloatType{10,3,5} ]
```
