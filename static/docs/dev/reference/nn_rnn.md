# RNN module

Applies a multi-layer Elman RNN with \\\tanh\\ or \\\mbox{ReLU}\\
non-linearity to an input sequence.

## Usage

``` r
nn_rnn(
  input_size,
  hidden_size,
  num_layers = 1,
  nonlinearity = NULL,
  bias = TRUE,
  batch_first = FALSE,
  dropout = 0,
  bidirectional = FALSE,
  ...
)
```

## Arguments

- input_size:

  The number of expected features in the input `x`

- hidden_size:

  The number of features in the hidden state `h`

- num_layers:

  Number of recurrent layers. E.g., setting `num_layers=2` would mean
  stacking two RNNs together to form a `stacked RNN`, with the second
  RNN taking in outputs of the first RNN and computing the final
  results. Default: 1

- nonlinearity:

  The non-linearity to use. Can be either `'tanh'` or `'relu'`. Default:
  `'tanh'`

- bias:

  If `FALSE`, then the layer does not use bias weights `b_ih` and
  `b_hh`. Default: `TRUE`

- batch_first:

  If `TRUE`, then the input and output tensors are provided as
  `(batch, seq, feature)`. Default: `FALSE`

- dropout:

  If non-zero, introduces a `Dropout` layer on the outputs of each RNN
  layer except the last layer, with dropout probability equal to
  `dropout`. Default: 0

- bidirectional:

  If `TRUE`, becomes a bidirectional RNN. Default: `FALSE`

- ...:

  other arguments that can be passed to the super class.

## Details

For each element in the input sequence, each layer computes the
following function:

\$\$ h_t = \tanh(W\_{ih} x_t + b\_{ih} + W\_{hh} h\_{(t-1)} + b\_{hh})
\$\$

where \\h_t\\ is the hidden state at time `t`, \\x_t\\ is the input at
time `t`, and \\h\_{(t-1)}\\ is the hidden state of the previous layer
at time `t-1` or the initial hidden state at time `0`. If `nonlinearity`
is `'relu'`, then \\\mbox{ReLU}\\ is used instead of \\\tanh\\.

## Inputs

- **input** of shape `(seq_len, batch, input_size)`: tensor containing
  the features of the input sequence. The input can also be a packed
  variable length sequence.

- **h_0** of shape `(num_layers * num_directions, batch, hidden_size)`:
  tensor containing the initial hidden state for each element in the
  batch. Defaults to zero if not provided. If the RNN is bidirectional,
  num_directions should be 2, else it should be 1.

## Outputs

- **output** of shape `(seq_len, batch, num_directions * hidden_size)`:
  tensor containing the output features (`h_t`) from the last layer of
  the RNN, for each `t`. If a :class:`nn_packed_sequence` has been given
  as the input, the output will also be a packed sequence. For the
  unpacked case, the directions can be separated using
  `output$view(seq_len, batch, num_directions, hidden_size)`, with
  forward and backward being direction `0` and `1` respectively.
  Similarly, the directions can be separated in the packed case.

- **h_n** of shape `(num_layers * num_directions, batch, hidden_size)`:
  tensor containing the hidden state for `t = seq_len`. Like *output*,
  the layers can be separated using
  `h_n$view(num_layers, num_directions, batch, hidden_size)`.

## Shape

- Input1: \\(L, N, H\_{in})\\ tensor containing input features where
  \\H\_{in}=\mbox{input\\size}\\ and `L` represents a sequence length.

- Input2: \\(S, N, H\_{out})\\ tensor containing the initial hidden
  state for each element in the batch. \\H\_{out}=\mbox{hidden\\size}\\
  Defaults to zero if not provided. where \\S=\mbox{num\\layers} \*
  \mbox{num\\directions}\\ If the RNN is bidirectional, num_directions
  should be 2, else it should be 1.

- Output1: \\(L, N, H\_{all})\\ where \\H\_{all}=\mbox{num\\directions}
  \* \mbox{hidden\\size}\\

- Output2: \\(S, N, H\_{out})\\ tensor containing the next hidden state
  for each element in the batch

## Attributes

- `weight_ih_l[k]`: the learnable input-hidden weights of the k-th
  layer, of shape `(hidden_size, input_size)` for `k = 0`. Otherwise,
  the shape is `(hidden_size, num_directions * hidden_size)`

- `weight_hh_l[k]`: the learnable hidden-hidden weights of the k-th
  layer, of shape `(hidden_size, hidden_size)`

- `bias_ih_l[k]`: the learnable input-hidden bias of the k-th layer, of
  shape `(hidden_size)`

- `bias_hh_l[k]`: the learnable hidden-hidden bias of the k-th layer, of
  shape `(hidden_size)`

## Note

All the weights and biases are initialized from \\\mathcal{U}(-\sqrt{k},
\sqrt{k})\\ where \\k = \frac{1}{\mbox{hidden\\size}}\\

## Examples

``` r
if (torch_is_installed()) {
rnn <- nn_rnn(10, 20, 2)
input <- torch_randn(5, 3, 10)
h0 <- torch_randn(2, 3, 20)
rnn(input, h0)
}
#> [[1]]
#> torch_tensor
#> (1,.,.) = 
#> Columns 1 to 9 -0.0542  0.1835 -0.0634 -0.4918  0.0991  0.4309  0.0444  0.9614  0.7530
#>   0.8977 -0.6567 -0.3049  0.1744  0.4970  0.4118 -0.3087  0.5082 -0.1547
#>   0.3600 -0.8667  0.3535 -0.7694 -0.0801  0.0716  0.6152  0.4354  0.0450
#> 
#> Columns 10 to 18  0.1665 -0.0190  0.3352 -0.4747 -0.0285  0.7930  0.2580 -0.0909  0.4057
#>  -0.6018  0.4501  0.1671 -0.7393  0.8711  0.1244  0.3867  0.7107  0.7059
#>   0.3247  0.7775  0.8872 -0.9120  0.1854 -0.5741  0.8841  0.7444  0.8014
#> 
#> Columns 19 to 20 -0.6498 -0.4861
#>   0.0234 -0.1043
#>  -0.4283  0.5599
#> 
#> (2,.,.) = 
#> Columns 1 to 9  0.0168 -0.0146 -0.1718 -0.2561 -0.3076  0.1056  0.2267  0.0065  0.4200
#>  -0.1849 -0.2806 -0.2832 -0.3407 -0.7535 -0.4482  0.2288  0.0813 -0.2388
#>  -0.0739 -0.1190  0.4510 -0.5890 -0.2553  0.0228  0.6488  0.4168  0.2531
#> 
#> Columns 10 to 18 -0.0214  0.1755 -0.1226  0.1333  0.3339  0.5144 -0.4348  0.2085 -0.2504
#>   0.7307 -0.5456  0.1526 -0.4719 -0.0519  0.5070  0.1903  0.5459  0.0000
#>   0.6892  0.6949  0.5164 -0.4355 -0.1940  0.5217  0.1046  0.4181  0.5781
#> 
#> Columns 19 to 20  0.6084  0.1766
#>  -0.3688 -0.3572
#>  -0.3427  0.6298
#> 
#> (3,.,.) = 
#> Columns 1 to 9  0.2588 -0.4335  0.4990 -0.0991 -0.4351 -0.4160 -0.1356  0.0200 -0.4616
#>   0.5966 -0.0596 -0.2890  0.1960 -0.1255  0.3395  0.2664  0.3052  0.1792
#>   0.2441 -0.0826  0.1753 -0.2226 -0.0438  0.3917  0.5726  0.3285  0.3188
#> ... [the output was truncated (use n=-1 to disable)]
#> [ CPUFloatType{5,3,20} ][ grad_fn = <StackBackward0> ]
#> 
#> [[2]]
#> torch_tensor
#> (1,.,.) = 
#> Columns 1 to 9 -0.3986 -0.6694  0.0949  0.1055  0.3027 -0.8069 -0.1078 -0.1666 -0.0499
#>  -0.5310 -0.1517 -0.6771 -0.0356 -0.0071  0.4086  0.4755 -0.4304  0.4638
#>   0.4065  0.3784  0.4086  0.4199 -0.8076 -0.0408 -0.1331 -0.3860  0.8650
#> 
#> Columns 10 to 18 -0.5847 -0.2358  0.5959 -0.0678  0.4594 -0.1094 -0.1847  0.6286 -0.0882
#>  -0.1282  0.8209 -0.0930 -0.3784 -0.1746  0.7964  0.2964  0.3632 -0.0748
#>  -0.4084 -0.1933  0.2242  0.7184 -0.5321  0.8262 -0.8373 -0.8231 -0.2096
#> 
#> Columns 19 to 20 -0.8082  0.1487
#>  -0.1091  0.5082
#>   0.5316 -0.4686
#> 
#> (2,.,.) = 
#> Columns 1 to 9  0.0854 -0.1744  0.0602 -0.5694 -0.5346  0.1206 -0.1085  0.1229 -0.3682
#>   0.4818 -0.3018 -0.0061  0.1569 -0.0186  0.3564  0.0930 -0.1996 -0.1791
#>  -0.0825  0.1423  0.1780 -0.2017  0.3072  0.1508  0.0802  0.1848  0.6229
#> 
#> Columns 10 to 18 -0.0007  0.3089 -0.2203  0.0741  0.0667  0.6278 -0.1222  0.2095 -0.3124
#>  -0.0710  0.6861 -0.1215 -0.1302  0.4695  0.3758 -0.0035  0.4252  0.3512
#>   0.0503  0.5827  0.3009 -0.2182 -0.1888  0.4022  0.3974  0.2165 -0.0101
#> 
#> Columns 19 to 20  0.1201  0.4415
#>  -0.4776 -0.3219
#>  -0.1294  0.3787
#> [ CPUFloatType{2,3,20} ][ grad_fn = <StackBackward0> ]
#> 
```
