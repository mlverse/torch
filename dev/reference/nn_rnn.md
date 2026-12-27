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
#> Columns 1 to 9  0.1397 -0.7907 -0.6459  0.4398  0.7799 -0.1688  0.5909  0.1015  0.4647
#>  -0.7188  0.6176 -0.1631 -0.5519  0.1828 -0.6776  0.2963 -0.3504 -0.1933
#>  -0.7731 -0.0744 -0.0454  0.1521 -0.2292 -0.6863 -0.7977  0.4532  0.5692
#> 
#> Columns 10 to 18 -0.0175  0.8098  0.6155  0.7682 -0.9242 -0.5829 -0.0102  0.7752 -0.7835
#>  -0.7790 -0.1563 -0.4990 -0.1002 -0.2346  0.7445 -0.3204  0.1469  0.1217
#>  -0.8727  0.2712 -0.0848 -0.3550  0.1382  0.2291  0.6277  0.7274 -0.4764
#> 
#> Columns 19 to 20  0.0979 -0.1800
#>   0.2735  0.0318
#>  -0.3571  0.5484
#> 
#> (2,.,.) = 
#> Columns 1 to 9 -0.2413  0.5491  0.1956  0.4117 -0.0147 -0.0738 -0.3172  0.1479 -0.3538
#>  -0.5697  0.3454 -0.2339 -0.1409  0.3057 -0.5999  0.0881 -0.3590  0.4390
#>  -0.3344  0.5873  0.2113 -0.3044  0.5927 -0.2101  0.0452  0.0391 -0.2240
#> 
#> Columns 10 to 18  0.0698  0.0152  0.1384  0.4297  0.0530  0.2161  0.4935  0.4405 -0.2604
#>  -0.7350 -0.0786  0.0234 -0.2700 -0.1758  0.2001  0.0506 -0.0377 -0.5655
#>  -0.8723  0.4916 -0.4793 -0.4036 -0.6683  0.3724 -0.2033  0.4917 -0.4171
#> 
#> Columns 19 to 20  0.2725 -0.3104
#>   0.0159  0.1186
#>  -0.2618 -0.3311
#> 
#> (3,.,.) = 
#> Columns 1 to 9 -0.3484  0.5188  0.3339 -0.0042  0.6205 -0.5397 -0.2903  0.2971 -0.3573
#>  -0.1765  0.4800  0.1731  0.1935 -0.1971 -0.5466 -0.1745  0.0885  0.0184
#>   0.1792  0.3835  0.2487  0.1047 -0.1149 -0.7552  0.3018 -0.1940  0.3239
#> ... [the output was truncated (use n=-1 to disable)]
#> [ CPUFloatType{5,3,20} ][ grad_fn = <StackBackward0> ]
#> 
#> [[2]]
#> torch_tensor
#> (1,.,.) = 
#> Columns 1 to 9  0.6549 -0.4931  0.7262 -0.0826 -0.6787 -0.4549 -0.3264 -0.4452  0.2909
#>  -0.8546  0.6968  0.0885 -0.2449  0.5298  0.1718 -0.8617  0.4623 -0.5077
#>  -0.2014  0.3907  0.2713 -0.1168 -0.1962  0.0082 -0.1372 -0.3034  0.6974
#> 
#> Columns 10 to 18  0.5773 -0.3039 -0.4227  0.5881  0.6867  0.1039  0.2340  0.5387 -0.2556
#>  -0.7858 -0.2873  0.9015 -0.8978  0.2879 -0.6628 -0.5933 -0.8315  0.5794
#>   0.3718  0.0066  0.4303 -0.1523  0.1440  0.0029  0.1170 -0.0085 -0.1293
#> 
#> Columns 19 to 20  0.4092 -0.6018
#>   0.1781  0.8181
#>  -0.5083 -0.6920
#> 
#> (2,.,.) = 
#> Columns 1 to 9  0.0627  0.4957  0.4043  0.0581  0.5061 -0.5952 -0.3258 -0.2498  0.0794
#>  -0.4889  0.4721 -0.1854  0.6020  0.2056 -0.3783 -0.0415  0.6439 -0.0703
#>   0.0933 -0.2487  0.3066 -0.5362 -0.0269 -0.6778  0.2931  0.0617  0.1762
#> 
#> Columns 10 to 18 -0.1976 -0.0525  0.1158 -0.0495 -0.3983 -0.1892 -0.0779  0.1030 -0.1336
#>   0.2152 -0.4903 -0.2322  0.4842 -0.8775 -0.0737  0.8073  0.6990 -0.6365
#>  -0.2270  0.0913  0.2710  0.2434 -0.5041 -0.0596  0.3808  0.4846 -0.3808
#> 
#> Columns 19 to 20 -0.2063 -0.3002
#>   0.0558 -0.1496
#>  -0.0281 -0.4459
#> [ CPUFloatType{2,3,20} ][ grad_fn = <StackBackward0> ]
#> 
```
