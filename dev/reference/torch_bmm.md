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
#> -1.8544  1.5254  2.6280 -1.7433 -1.9619
#>  -1.3728 -0.2656  1.0414  1.1682  1.8320
#>   0.5321 -1.3543 -1.1943  1.3228  2.8099
#> 
#> (2,.,.) = 
#>  0.6598  0.6246 -1.2141  1.1564 -0.4595
#>  -0.8158 -0.4253 -1.1960 -0.0502  1.8570
#>   0.8163 -1.1566  1.0176 -0.9042 -1.7898
#> 
#> (3,.,.) = 
#>  3.1100 -2.5320  2.8676  1.5985  2.4985
#>  -0.5375 -1.4392  1.0653  0.5509  1.1687
#>  -0.9598  1.6551 -1.0115 -1.3755  0.4973
#> 
#> (4,.,.) = 
#> -1.3523  1.0845 -0.0754 -0.6251 -0.5851
#>   3.2144 -3.0650  2.4750  1.7725 -4.3268
#>  -1.2936 -0.1369  0.0922  0.1238  1.6277
#> 
#> (5,.,.) = 
#>  1.4610 -0.9572  1.8886  3.1451  2.5342
#>  -0.5815 -2.3921  1.1927  1.9044  1.5002
#>  -1.7090  0.3948  0.8350 -1.9472 -1.3224
#> 
#> (6,.,.) = 
#> -2.5336  1.4565  1.4950 -1.1905 -0.9673
#>   4.1762  0.2333  3.7619 -0.2290  2.5290
#>   3.5108  2.6851  1.1446  1.7130  2.5836
#> 
#> ... [the output was truncated (use n=-1 to disable)]
#> [ CPUFloatType{10,3,5} ]
```
