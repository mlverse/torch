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
#> -0.8852 -0.2250
#>  -2.0092  0.5262
#> 
#> (1,2,.,.) = 
#>  0.3759  0.5287
#>   0.3176  1.1445
#> 
#> (1,3,.,.) = 
#> -1.0256  0.6317
#>   1.2984  0.4610
#> 
#> (1,4,.,.) = 
#> -1.3117  0.2161
#>  -0.9521 -1.1422
#> [ CPUFloatType{1,4,2,2} ]
#> torch_tensor
#> (1,1,.,.) = 
#> -0.8852 -0.2250
#>  -2.0092  0.5262
#> 
#> (1,2,.,.) = 
#> -1.0256  0.6317
#>   1.2984  0.4610
#> 
#> (1,3,.,.) = 
#>  0.3759  0.5287
#>   0.3176  1.1445
#> 
#> (1,4,.,.) = 
#> -1.3117  0.2161
#>  -0.9521 -1.1422
#> [ CPUFloatType{1,4,2,2} ]
```
