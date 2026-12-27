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
#> -0.0015
#> -0.0496
#>  0.1038
#> -0.1276
#> -0.0083
#> -0.0475
#>  0.1057
#>  0.1945
#> -0.0632
#>  0.0917
#>  0.0743
#> -0.0079
#> -0.0029
#> -0.0220
#>  0.0596
#>  0.0778
#> -0.0477
#>  0.0457
#> -0.1177
#>  0.0041
#> -0.1009
#> -0.0369
#> -0.0002
#>  0.1493
#>  0.1796
#> -0.0896
#> -0.0083
#>  0.0583
#>  0.0408
#> -0.0413
#> ... [the output was truncated (use n=-1 to disable)]
#> [ CPUFloatType{100} ]
```
