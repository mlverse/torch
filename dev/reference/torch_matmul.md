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
#>  0.1390 -0.3301  0.6748 -1.4416  0.3506
#>   2.9173  4.3817 -3.0204  0.2317  0.4560
#>   3.7439  5.6524 -2.5562 -3.0941  1.3071
#> 
#> (2,.,.) = 
#> -3.4170 -7.1787  2.4621  1.6690 -1.1194
#>  -1.5856 -2.4251  1.0854  0.3916 -0.4294
#>   2.4764  2.3424  0.2883  1.3688  0.7096
#> 
#> (3,.,.) = 
#> -0.3480  1.9211  1.2407  4.1484 -0.3200
#>  -0.6766 -3.4734  0.7925  3.0169 -0.6395
#>  -1.1787 -2.1003  0.6674 -1.0959 -0.1733
#> 
#> (4,.,.) = 
#>  0.2318 -0.9328  1.7181  1.4846  0.1493
#>  -0.7130  2.1676  1.1965  7.6300 -0.8953
#>  -3.1252 -5.9363  2.4858 -3.5763 -0.2482
#> 
#> (5,.,.) = 
#>  3.5069  3.5646 -1.7974  3.9387  0.3148
#>   3.4977  4.5303 -2.1793  2.6227  0.4693
#>  -4.3041 -4.0737  0.6320  0.8347 -1.4506
#> 
#> (6,.,.) = 
#>  1.8228  2.1692 -0.3063  3.2281  0.1423
#>  -0.4892 -2.3218 -0.1866  4.1493 -0.8688
#>   2.6976  5.0467 -1.8067 -4.9980  1.3789
#> 
#> ... [the output was truncated (use n=-1 to disable)]
#> [ CPUFloatType{10,3,5} ]
```
