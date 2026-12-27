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
#> -0.5880  1.8174 -0.1836  1.0106  0.0287
#>   0.0431  1.9007 -2.5204  0.8067  0.2167
#>   0.7217 -2.1902  4.7239  0.2171 -0.8123
#> 
#> (2,.,.) = 
#>  1.4587 -1.9218  0.5574 -1.5637 -2.4889
#>  -3.5519  3.7142 -0.2503  1.0985  5.4384
#>  -2.1725  1.1545 -0.0062  3.5665  2.6645
#> 
#> (3,.,.) = 
#>  0.1345 -0.1983 -0.3541  0.7837 -1.8826
#>  -1.4498 -0.3909 -0.0113 -2.7873  1.2180
#>  -0.6181 -3.5604  1.6262 -0.6867  0.8910
#> 
#> (4,.,.) = 
#> -1.3323  4.6570 -1.4062 -0.7713  0.6086
#>  -1.2510 -3.7280  3.4428 -0.3766 -1.9994
#>   1.8030  4.7644  0.0334  0.3566 -0.0708
#> 
#> (5,.,.) = 
#> -0.6906  0.6781  0.6533 -1.6200 -0.1198
#>  -2.0886  3.2056 -0.6054  0.9211 -3.5540
#>   0.2233 -0.3119  0.3100 -0.5583  0.5803
#> 
#> (6,.,.) = 
#>  2.4715  1.3810 -0.4407 -0.3707 -3.6272
#>   1.0406  0.2220  1.7406 -0.8776  0.9371
#>   3.6244  2.0444  1.3702 -0.6292 -3.6659
#> 
#> ... [the output was truncated (use n=-1 to disable)]
#> [ CPUFloatType{10,3,5} ]
```
