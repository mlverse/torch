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
#>  1.0530  0.6143 -0.5409 -1.8993 -4.0903
#>  -2.6126 -1.7172  2.2756  2.2378  2.3544
#>  -0.7943  1.7702  0.9925 -0.0112  1.5785
#> 
#> (2,.,.) = 
#>  4.5580 -1.7848 -0.2762  0.0914 -3.8558
#>  -3.1003  1.8107  0.9623  0.2349  3.3511
#>  -1.6523  0.2026 -0.4425 -0.3309  0.6164
#> 
#> (3,.,.) = 
#>  0.4146 -0.1407 -0.6999  1.2410  3.6612
#>   0.6894 -0.5433 -1.1990 -0.4791 -0.9881
#>  -2.0279 -0.8882  1.3111  0.1496 -1.2822
#> 
#> (4,.,.) = 
#>  3.3230  0.0275 -0.4908 -0.6853 -2.7344
#>  -2.1122  0.5756  0.4938  0.4698  2.4108
#>   0.8914  2.7132 -3.8387 -2.8288 -0.1355
#> 
#> (5,.,.) = 
#>  2.6611  0.0156 -1.6541 -0.2785 -0.1179
#>   0.4093  2.8650  0.0206 -0.2921  2.7889
#>   0.8432  0.7899 -0.7671 -0.3275  0.6269
#> 
#> (6,.,.) = 
#>  0.7065  0.9640  0.3671 -1.0250 -2.1529
#>  -0.6502  1.7023 -1.9326 -1.9837 -0.6077
#>   1.8031 -3.4546  3.7797  2.7579 -2.1742
#> 
#> ... [the output was truncated (use n=-1 to disable)]
#> [ CPUFloatType{10,3,5} ]
```
