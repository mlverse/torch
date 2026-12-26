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
#> -0.7679 -0.4742
#>  -0.2631 -0.1516
#> 
#> (1,2,.,.) = 
#>  0.4435  0.3820
#>   1.8894 -1.4110
#> 
#> (1,3,.,.) = 
#> -0.3942  0.0176
#>  -0.0192  0.7382
#> 
#> (1,4,.,.) = 
#> -0.6308 -1.1873
#>  -0.6249 -1.1533
#> [ CPUFloatType{1,4,2,2} ]
#> torch_tensor
#> (1,1,.,.) = 
#> -0.7679 -0.4742
#>  -0.2631 -0.1516
#> 
#> (1,2,.,.) = 
#> -0.3942  0.0176
#>  -0.0192  0.7382
#> 
#> (1,3,.,.) = 
#>  0.4435  0.3820
#>   1.8894 -1.4110
#> 
#> (1,4,.,.) = 
#> -0.6308 -1.1873
#>  -0.6249 -1.1533
#> [ CPUFloatType{1,4,2,2} ]
```
