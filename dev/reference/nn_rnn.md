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
#> Columns 1 to 9  0.3275 -0.7936  0.2425 -0.0274 -0.3724  0.2139  0.7632 -0.2058  0.4642
#>   0.7385  0.3823 -0.3389  0.1085 -0.6352  0.2608  0.5656 -0.3732  0.7262
#>  -0.6323 -0.0633 -0.2450 -0.7074 -0.0818 -0.8764 -0.3705 -0.0084 -0.0877
#> 
#> Columns 10 to 18 -0.5639 -0.1696 -0.7366  0.6828  0.6424 -0.1168  0.6997  0.2555 -0.2944
#>   0.2089  0.1472 -0.7596 -0.4318  0.2266 -0.2921  0.0879  0.5558 -0.7149
#>  -0.3763 -0.7585 -0.0137 -0.6034  0.5791  0.1565 -0.3618 -0.6215 -0.7657
#> 
#> Columns 19 to 20 -0.7085  0.1912
#>  -0.8057 -0.3623
#>  -0.1999 -0.7560
#> 
#> (2,.,.) = 
#> Columns 1 to 9 -0.3560 -0.6392 -0.0916 -0.0539 -0.5819  0.3586  0.6377 -0.1791  0.0099
#>  -0.1192 -0.0467 -0.3138  0.0403 -0.3146 -0.4522  0.0950  0.0006  0.3450
#>   0.2775 -0.1547 -0.2051  0.7896 -0.3245 -0.3677  0.2606 -0.3759  0.1119
#> 
#> Columns 10 to 18  0.2846 -0.2406 -0.2454 -0.5639 -0.0994  0.0603  0.5471  0.3285 -0.4750
#>   0.2703 -0.6997  0.1444 -0.7189  0.5072  0.3381  0.6347 -0.0632 -0.4381
#>  -0.2181 -0.2786 -0.5168 -0.8242  0.5546  0.4732  0.0679 -0.1386 -0.1353
#> 
#> Columns 19 to 20 -0.2633  0.0959
#>   0.2916  0.0539
#>  -0.3866 -0.5886
#> 
#> (3,.,.) = 
#> Columns 1 to 9  0.2237 -0.4025 -0.1195  0.4408 -0.3371  0.2460  0.5099 -0.0225  0.1752
#>   0.6810 -0.3713  0.0283  0.2295 -0.2362 -0.3436  0.5077  0.1633 -0.1519
#>  -0.0937 -0.0028 -0.4343  0.5581 -0.4198 -0.2928  0.4543 -0.0821  0.1156
#> ... [the output was truncated (use n=-1 to disable)]
#> [ CPUFloatType{5,3,20} ][ grad_fn = <StackBackward0> ]
#> 
#> [[2]]
#> torch_tensor
#> (1,.,.) = 
#> Columns 1 to 9  0.4597  0.3609 -0.2931 -0.1055  0.1125 -0.1039 -0.7593  0.0236  0.4678
#>   0.5161 -0.4696  0.2294 -0.4622  0.4403 -0.2213 -0.3824  0.2035  0.0113
#>   0.1560 -0.1151  0.6273 -0.6163 -0.0505 -0.6341 -0.4841  0.0523  0.3741
#> 
#> Columns 10 to 18  0.3724  0.3127  0.1461  0.0159  0.5363  0.7690 -0.4086 -0.4070 -0.0303
#>  -0.2974 -0.2450  0.3465 -0.3565  0.3557  0.6238 -0.2860 -0.5362  0.3889
#>   0.2009  0.1241  0.1777 -0.3974  0.7511 -0.2246 -0.5571 -0.0633  0.1688
#> 
#> Columns 19 to 20 -0.2963  0.6167
#>  -0.3057  0.6109
#>  -0.2384  0.5458
#> 
#> (2,.,.) = 
#> Columns 1 to 9 -0.1612 -0.0677  0.2754  0.1781 -0.3139 -0.2464  0.1116 -0.1365  0.2457
#>   0.1360  0.1858 -0.0667  0.2489  0.1700 -0.5860  0.3228  0.0860  0.0943
#>   0.0402 -0.1868 -0.1037  0.1598 -0.1613 -0.4305  0.0810  0.2160  0.0740
#> 
#> Columns 10 to 18  0.3248 -0.6940 -0.1702 -0.5272  0.0672  0.1483 -0.1463  0.2108 -0.2469
#>   0.2089 -0.5516 -0.2633 -0.6007 -0.1321  0.1010  0.1270 -0.1880 -0.5402
#>   0.4195 -0.7576 -0.2057 -0.0571  0.4702  0.0747 -0.0008  0.0288 -0.2699
#> 
#> Columns 19 to 20  0.1195 -0.1894
#>   0.0717 -0.0691
#>  -0.2076  0.0021
#> [ CPUFloatType{2,3,20} ][ grad_fn = <StackBackward0> ]
#> 
```
