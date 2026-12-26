# Matmul

Matmul

## Usage

``` r
torch_matmul(self, other)
```

## Arguments

- self:

  (Tensor) the first tensor to be multiplied

- other:

  (Tensor) the second tensor to be multiplied

## Note

    The 1-dimensional dot product version of this function does not support an `out` parameter.

## matmul(input, other, out=NULL) -\> Tensor

Matrix product of two tensors.

The behavior depends on the dimensionality of the tensors as follows:

- If both tensors are 1-dimensional, the dot product (scalar) is
  returned.

- If both arguments are 2-dimensional, the matrix-matrix product is
  returned.

- If the first argument is 1-dimensional and the second argument is
  2-dimensional, a 1 is prepended to its dimension for the purpose of
  the matrix multiply. After the matrix multiply, the prepended
  dimension is removed.

- If the first argument is 2-dimensional and the second argument is
  1-dimensional, the matrix-vector product is returned.

- If both arguments are at least 1-dimensional and at least one argument
  is N-dimensional (where N \> 2), then a batched matrix multiply is
  returned. If the first argument is 1-dimensional, a 1 is prepended to
  its dimension for the purpose of the batched matrix multiply and
  removed after. If the second argument is 1-dimensional, a 1 is
  appended to its dimension for the purpose of the batched matrix
  multiple and removed after. The non-matrix (i.e. batch) dimensions are
  broadcasted (and thus must be broadcastable). For example, if `input`
  is a \\(j \times 1 \times n \times m)\\ tensor and `other` is a \\(k
  \times m \times p)\\ tensor, `out` will be an \\(j \times k \times n
  \times p)\\ tensor.

## Examples

``` r
if (torch_is_installed()) {

# vector x vector
tensor1 = torch_randn(c(3))
tensor2 = torch_randn(c(3))
torch_matmul(tensor1, tensor2)
# matrix x vector
tensor1 = torch_randn(c(3, 4))
tensor2 = torch_randn(c(4))
torch_matmul(tensor1, tensor2)
# batched matrix x broadcasted vector
tensor1 = torch_randn(c(10, 3, 4))
tensor2 = torch_randn(c(4))
torch_matmul(tensor1, tensor2)
# batched matrix x batched matrix
tensor1 = torch_randn(c(10, 3, 4))
tensor2 = torch_randn(c(10, 4, 5))
torch_matmul(tensor1, tensor2)
# batched matrix x broadcasted matrix
tensor1 = torch_randn(c(10, 3, 4))
tensor2 = torch_randn(c(4, 5))
torch_matmul(tensor1, tensor2)
}
#> torch_tensor
#> (1,.,.) = 
#> -1.7379  0.0512  0.9496  0.3213  0.9008
#>  -0.4007  0.0506 -1.3633 -2.0988 -0.9445
#>   6.2948 -1.1943 -0.7293  2.6130  2.3704
#> 
#> (2,.,.) = 
#>  4.5232  0.0241 -1.7507  0.5962 -0.1759
#>  -3.1423  1.3897 -3.2383 -5.2995 -1.4492
#>   2.8079 -2.6030  2.6861  3.1051 -0.8625
#> 
#> (3,.,.) = 
#>  4.0401  2.3237 -4.9976 -1.8402  1.4154
#>  -2.3291  0.9810  0.4891 -0.3331 -0.9630
#>  -0.2432  0.2058  2.0777  3.2013  3.1507
#> 
#> (4,.,.) = 
#> -1.4141 -0.0854  3.4803  3.9690  2.8669
#>  -1.7032 -0.2700 -0.2554 -1.5718 -0.0521
#>   0.3657 -1.0948  0.1420 -1.1797 -4.2012
#> 
#> (5,.,.) = 
#> -1.7589 -0.5008 -0.3844 -2.5272 -3.1250
#>   0.0491 -1.1254  0.7822 -0.2744 -2.5418
#>  -2.9854  1.6119  1.6579  1.8968  2.8145
#> 
#> (6,.,.) = 
#>  0.4139  1.6641  1.6908  4.5628  5.3021
#>  -1.5674  1.5916  1.2049  2.3190  3.4530
#>   6.0471 -0.7814 -2.6108 -0.2633 -1.0281
#> 
#> ... [the output was truncated (use n=-1 to disable)]
#> [ CPUFloatType{10,3,5} ]
```
