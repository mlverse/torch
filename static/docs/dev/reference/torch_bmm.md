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
#>  0.8402  1.5245 -0.6309  2.3197  0.9116
#>   2.1100 -1.9468 -4.0983  3.9787  1.3065
#>  -1.6904 -1.2368  0.3940 -0.8337 -0.4763
#> 
#> (2,.,.) = 
#>  1.0337 -3.1847  2.3177 -1.7574  1.8662
#>  -1.4657  0.9487 -1.4310  1.3150 -1.9902
#>  -0.6143  1.0054 -0.6012 -0.3608 -2.2692
#> 
#> (3,.,.) = 
#> -0.9652 -0.7662 -0.7830  2.2105 -2.0243
#>  -0.8817 -1.5482  0.7893  3.2490 -2.9256
#>  -2.5447 -1.5191 -1.8551  2.4534 -2.3858
#> 
#> (4,.,.) = 
#> -1.9914  1.4666 -0.5163  1.7294 -2.1453
#>   2.1783 -0.1885 -0.0033 -4.7666  1.0112
#>   3.5907 -1.4416  0.5190 -5.3263  2.7835
#> 
#> (5,.,.) = 
#>  0.8745 -1.6818  0.4306 -0.1201  0.9827
#>   1.4896 -3.2100  1.1726  0.4852 -0.3778
#>   1.7729 -0.3409  5.2666  2.5837 -4.3100
#> 
#> (6,.,.) = 
#> -0.3327  0.3596 -0.2375 -1.3238  2.9598
#>   0.3802  0.0352  1.0896 -1.4150 -2.6485
#>   0.4091 -0.8434  1.2335 -1.7506 -2.0722
#> 
#> ... [the output was truncated (use n=-1 to disable)]
#> [ CPUFloatType{10,3,5} ]
```
