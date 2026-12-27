# Cosine_similarity

Cosine_similarity

## Usage

``` r
torch_cosine_similarity(x1, x2, dim = 2L, eps = 1e-08)
```

## Arguments

- x1:

  (Tensor) First input.

- x2:

  (Tensor) Second input (of size matching x1).

- dim:

  (int, optional) Dimension of vectors. Default: 1

- eps:

  (float, optional) Small value to avoid division by zero. Default: 1e-8

## cosine_similarity(x1, x2, dim=1, eps=1e-8) -\> Tensor

Returns cosine similarity between x1 and x2, computed along dim.

\$\$ \mbox{similarity} = \frac{x_1 \cdot x_2}{\max(\Vert x_1 \Vert \_2
\cdot \Vert x_2 \Vert \_2, \epsilon)} \$\$

## Examples

``` r
if (torch_is_installed()) {

input1 = torch_randn(c(100, 128))
input2 = torch_randn(c(100, 128))
output = torch_cosine_similarity(input1, input2)
output
}
#> torch_tensor
#>  0.0864
#> -0.0591
#>  0.0959
#> -0.0390
#>  0.0441
#> -0.1233
#>  0.0745
#> -0.0965
#>  0.1643
#> -0.0122
#> -0.0329
#>  0.0109
#> -0.0308
#>  0.1137
#>  0.0544
#>  0.0747
#>  0.0264
#>  0.0010
#> -0.0434
#>  0.0211
#> -0.0684
#> -0.0097
#>  0.1648
#> -0.1218
#>  0.1186
#> -0.0290
#>  0.0524
#> -0.1408
#> -0.0248
#>  0.0078
#> ... [the output was truncated (use n=-1 to disable)]
#> [ CPUFloatType{100} ]
```
