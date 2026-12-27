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
#>  1.0997  0.4291
#>   0.3643  0.6489
#> 
#> (1,2,.,.) = 
#>  0.4173 -0.8132
#>   0.5988  0.3123
#> 
#> (1,3,.,.) = 
#>  0.1986  1.5025
#>   0.2422 -0.2804
#> 
#> (1,4,.,.) = 
#> -1.0790 -0.0982
#>  -0.6368 -2.0782
#> [ CPUFloatType{1,4,2,2} ]
#> torch_tensor
#> (1,1,.,.) = 
#>  1.0997  0.4291
#>   0.3643  0.6489
#> 
#> (1,2,.,.) = 
#>  0.1986  1.5025
#>   0.2422 -0.2804
#> 
#> (1,3,.,.) = 
#>  0.4173 -0.8132
#>   0.5988  0.3123
#> 
#> (1,4,.,.) = 
#> -1.0790 -0.0982
#>  -0.6368 -2.0782
#> [ CPUFloatType{1,4,2,2} ]
```
