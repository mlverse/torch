# Log1p

Log1p

## Usage

``` r
torch_log1p(self)
```

## Arguments

- self:

  (Tensor) the input tensor.

## Note

This function is more accurate than
[`torch_log`](https://torch.mlverse.org/docs/dev/reference/torch_log.md)
for small values of `input`

## log1p(input, out=NULL) -\> Tensor

Returns a new tensor with the natural logarithm of (1 + `input`).

\$\$ y_i = \log\_{e} (x_i + 1) \$\$

## Examples

``` r
if (torch_is_installed()) {

a = torch_randn(c(5))
a
torch_log1p(a)
}
#> torch_tensor
#> -1.3505
#>  0.2860
#> -1.4501
#>  0.1295
#> -1.0058
#> [ CPUFloatType{5} ]
```
