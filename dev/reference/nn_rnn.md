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
#> Columns 1 to 9 -0.3637  0.8085 -0.0385 -0.6286 -0.8419  0.1372 -0.5672  0.3978 -0.5132
#>   0.7670 -0.9106 -0.6077  0.4836  0.3077  0.2494  0.3582 -0.2207 -0.6005
#>  -0.1014 -0.7341  0.5707 -0.7296 -0.2556 -0.5795 -0.0865 -0.1967 -0.7539
#> 
#> Columns 10 to 18  0.3639 -0.4423  0.9452 -0.8015 -0.6949  0.4576 -0.6942 -0.6791  0.2342
#>  -0.3406  0.1577  0.1474  0.3461  0.6671 -0.3750  0.2276  0.7818 -0.3162
#>  -0.3692  0.5376 -0.5522  0.3346  0.8289  0.3878 -0.8260  0.8224  0.8873
#> 
#> Columns 19 to 20  0.1611 -0.0204
#>  -0.5308  0.1616
#>   0.2764  0.3655
#> 
#> (2,.,.) = 
#> Columns 1 to 9  0.0086 -0.2737 -0.1639  0.3626 -0.1047 -0.3134  0.2126  0.5668  0.0561
#>   0.3398 -0.4256  0.3807 -0.1826 -0.3194  0.1482 -0.1410  0.3689 -0.5446
#>  -0.0309 -0.5636  0.1290 -0.3220  0.4122 -0.4161 -0.3061  0.4387 -0.5658
#> 
#> Columns 10 to 18  0.1806  0.6299  0.2197 -0.0958  0.1597 -0.2582 -0.2832  0.3729 -0.3093
#>  -0.0687 -0.1213  0.2813 -0.3083  0.0357 -0.0876 -0.1755 -0.0554  0.5115
#>  -0.8551 -0.5441  0.0341 -0.1292  0.3534  0.6810  0.1615  0.4308  0.2183
#> 
#> Columns 19 to 20 -0.0191  0.6531
#>   0.0236 -0.0056
#>   0.4030  0.4416
#> 
#> (3,.,.) = 
#> Columns 1 to 9  0.6249 -0.3457 -0.3004 -0.3071  0.0219 -0.3738  0.3772  0.5057 -0.2280
#>   0.1906 -0.5659  0.3702 -0.1649 -0.1621 -0.1265  0.0221  0.3661  0.2449
#>   0.4609 -0.3888  0.0137 -0.1865  0.1651  0.1270 -0.2414  0.5935 -0.1265
#> ... [the output was truncated (use n=-1 to disable)]
#> [ CPUFloatType{5,3,20} ][ grad_fn = <StackBackward0> ]
#> 
#> [[2]]
#> torch_tensor
#> (1,.,.) = 
#> Columns 1 to 9  0.7757 -0.0958  0.0999  0.7379 -0.2144 -0.5165  0.6596  0.2870 -0.1393
#>   0.6817  0.2052  0.2163  0.1576  0.6107  0.0249  0.4043 -0.3095 -0.1704
#>   0.5495 -0.0561 -0.6924  0.3282  0.4922  0.4130  0.0632  0.7324 -0.5999
#> 
#> Columns 10 to 18  0.3477  0.7508 -0.7242 -0.7414  0.3934  0.3711 -0.4902  0.0276  0.3995
#>   0.2146  0.5522 -0.5804 -0.3248  0.2300  0.7238 -0.1548 -0.1391 -0.4682
#>   0.7489  0.2803 -0.4127  0.2159  0.6824  0.9178 -0.2105  0.3989 -0.0759
#> 
#> Columns 19 to 20  0.7637 -0.6906
#>   0.1896  0.2445
#>   0.0553 -0.4129
#> 
#> (2,.,.) = 
#> Columns 1 to 9  0.0510 -0.3385  0.2135  0.2229  0.4135 -0.0128 -0.1372  0.3104 -0.2524
#>   0.0696 -0.6179  0.2466 -0.0301 -0.3926 -0.2665 -0.0537 -0.2300  0.0062
#>   0.5139 -0.5775 -0.1484  0.0815 -0.1812 -0.1148 -0.1387  0.2631 -0.3673
#> 
#> Columns 10 to 18 -0.3035 -0.1628  0.0515  0.1712  0.3592  0.4847  0.2320  0.1029 -0.4965
#>  -0.3362 -0.1409  0.3534 -0.1047  0.3772  0.2372 -0.1995  0.0876 -0.1220
#>  -0.4960 -0.0394 -0.0871 -0.0872  0.3007  0.1498  0.5045  0.4039 -0.0085
#> 
#> Columns 19 to 20 -0.1971  0.3856
#>  -0.0136 -0.0975
#>  -0.0049  0.3379
#> [ CPUFloatType{2,3,20} ][ grad_fn = <StackBackward0> ]
#> 
```
