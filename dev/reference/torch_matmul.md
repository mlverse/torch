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
#>  1.9488  0.0464  2.6493 -0.6421  6.8659
#>   1.2563 -1.6034  0.6399  0.6562 -0.1422
#>   1.2782 -1.9618  0.3833  2.8730 -1.3901
#> 
#> (2,.,.) = 
#> -0.3843 -2.9610  4.7449  3.0625  4.2068
#>   0.6799 -5.9350  2.6921  4.8800 -3.4324
#>  -0.2864 -2.1565  1.9940  2.9350  0.1514
#> 
#> (3,.,.) = 
#> -2.2138  1.5942  0.9597 -3.1481  2.7153
#>   0.8185 -1.2306  2.4256  3.1702  3.2182
#>   0.2726  1.4711 -3.9296 -3.4433 -4.8519
#> 
#> (4,.,.) = 
#> -4.6678  0.7514  0.3079 -2.4778 -1.8650
#>   0.5437 -3.8499  4.6223  2.6566  3.4801
#>  -0.1238 -2.6679  4.6013 -0.4340  4.9592
#> 
#> (5,.,.) = 
#> -0.7844 -0.5369  0.9937  2.5319  0.2141
#>   1.5628 -0.4551 -0.3409  0.3548 -0.0798
#>   3.2841  2.6266 -4.5912  2.1173 -2.5924
#> 
#> (6,.,.) = 
#>  0.0757 -0.3946 -0.1159  5.2817 -1.3252
#>   0.7762  1.7776 -2.1018 -3.3373 -0.4659
#>   2.3577 -0.4450 -1.9373 -1.4730 -2.2986
#> 
#> ... [the output was truncated (use n=-1 to disable)]
#> [ CPUFloatType{10,3,5} ]
```
