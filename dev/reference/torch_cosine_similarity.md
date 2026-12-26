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
#> -0.0484
#>  0.0165
#>  0.0535
#> -0.0631
#>  0.1193
#> -0.1540
#>  0.1085
#>  0.1365
#> -0.0770
#> -0.0356
#>  0.0065
#>  0.1220
#>  0.0070
#> -0.0654
#> -0.0206
#> -0.0759
#>  0.0417
#> -0.0690
#> -0.2127
#>  0.0776
#> -0.1908
#>  0.1155
#> -0.2253
#> -0.0590
#> -0.0783
#>  0.0304
#> -0.0602
#> -0.0448
#> -0.0214
#> -0.0206
#> ... [the output was truncated (use n=-1 to disable)]
#> [ CPUFloatType{100} ]
```
