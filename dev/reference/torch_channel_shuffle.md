# Channel_shuffle

Channel_shuffle

## Usage

``` r
torch_channel_shuffle(self, groups)
```

## Arguments

- self:

  (Tensor) the input tensor

- groups:

  (int) number of groups to divide channels in and rearrange.

## Divide the channels in a tensor of shape

math:`(*, C , H, W)` :

Divide the channels in a tensor of shape \\(\*, C , H, W)\\ into g
groups and rearrange them as \\(\*, C \frac g, g, H, W)\\, while keeping
the original tensor shape.

## Examples

``` r
if (torch_is_installed()) {

input <- torch_randn(c(1, 4, 2, 2))
print(input)
output <- torch_channel_shuffle(input, 2)
print(output)
}
#> torch_tensor
#> (1,1,.,.) = 
#>  0.0598  0.4284
#>   0.6434  1.5828
#> 
#> (1,2,.,.) = 
#> -0.2300  0.3270
#>   1.7260  0.4732
#> 
#> (1,3,.,.) = 
#>  1.4108 -0.4476
#>   1.9692  0.5577
#> 
#> (1,4,.,.) = 
#> -0.0848  0.3623
#>  -0.1526 -0.0187
#> [ CPUFloatType{1,4,2,2} ]
#> torch_tensor
#> (1,1,.,.) = 
#>  0.0598  0.4284
#>   0.6434  1.5828
#> 
#> (1,2,.,.) = 
#>  1.4108 -0.4476
#>   1.9692  0.5577
#> 
#> (1,3,.,.) = 
#> -0.2300  0.3270
#>   1.7260  0.4732
#> 
#> (1,4,.,.) = 
#> -0.0848  0.3623
#>  -0.1526 -0.0187
#> [ CPUFloatType{1,4,2,2} ]
```
