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
#>  0.1276
#>  0.1022
#> -0.0154
#> -0.0374
#>  0.0340
#> -0.0211
#> -0.0023
#>  0.0325
#> -0.0544
#> -0.0835
#> -0.0498
#>  0.0598
#>  0.0831
#>  0.0329
#>  0.0363
#> -0.0417
#>  0.0290
#> -0.1000
#> -0.0440
#> -0.1387
#> -0.0146
#>  0.0167
#> -0.0204
#>  0.0269
#> -0.1377
#>  0.0777
#> -0.1742
#> -0.0752
#> -0.1198
#>  0.0928
#> ... [the output was truncated (use n=-1 to disable)]
#> [ CPUFloatType{100} ]
```
