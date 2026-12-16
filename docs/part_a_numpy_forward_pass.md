# Part A: CNN forward pass in NumPy

**Status:** implemented and tested; to be reviewed by the student before the demonstration.
Code: `src/models/numpy_cnn.py`. Tests: `tests/test_numpy_cnn.py`. Demonstration:
`notebooks/01_numpy_forward_pass.ipynb`.

Part A computes, with NumPy only, what a CNN does when one image goes in and class
probabilities and a loss come out. Nothing is trained. The weights are random (seeded), so the
output probabilities show the computation, not a prediction. Training is Part B, in PyTorch.

## Conventions

| Quantity | Shape | Note |
|---|---|---|
| image / feature map | (N, C, H, W) | batch, channels, height, width; same order as PyTorch |
| convolution weights | (C_out, C_in, k, k) | one k × k filter per input channel, per output channel |
| convolution bias | (C_out,) | one number per output channel |
| dense weights | (K, F) | K outputs, F inputs; same as `torch.nn.Linear` |
| labels | (N,) integers | 0 = Ovate, 1 = Lanceolate, 2 = Cordate |

Using PyTorch's layouts lets every result be compared with PyTorch number for number, and later
lets weights trained in Part B be loaded into this code if wanted.

## The operations

### 1. Convolution

For sample n, output channel o and output position (i, j), with stride s:

$$\text{out}[n,o,i,j] = b[o] + \sum_{c=0}^{C_{in}-1}\sum_{u=0}^{k-1}\sum_{v=0}^{k-1} x_{pad}[n,c,\,is+u,\,js+v]\; w[o,c,u,v]$$

A k × k window of every input channel is multiplied element by element with the filter, all
products are summed, and the bias is added. The window then moves by s pixels.

Output size along each axis, with padding p:

$$H_{out} = \left\lfloor \frac{H + 2p - k}{s} \right\rfloor + 1$$

Examples: 128 px, k = 3, p = 1, s = 1 gives 128; with p = 0 it gives 126.

- **Cross-correlation, not flipped convolution.** The filter is not flipped, as in PyTorch and
  every CNN library. Since the filters are learned, flipping would only mirror what is learned.
  The tests catch the difference: a flipped version fails them.
- **Zero padding** keeps the size unchanged with p = (k − 1)/2, so border pixels still sit at the
  centre of a window. A side effect, visible in the notebook: strong responses along the image
  border, where the paper background meets the added zeros.
- **Parameters:** C_out × C_in × k × k weights plus C_out biases. The same filter is used at every
  position (*weight sharing*). That is why a conv layer has far fewer parameters than a dense
  layer on the same input, and why it responds to a pattern wherever it appears (*translation
  equivariance*).
- **Implementation:** two loops over output positions. At each position, `np.tensordot` sums
  over (C_in, k, k) for all samples and all filters at once. This follows the formula directly.
  It is slow, about 0.7 s for one 128 px image through both conv layers, but it is fine for a
  demonstration.

### 2. ReLU

$$\text{ReLU}(z) = \max(0, z)$$

It is applied element-wise and keeps the shape. Without a non-linearity, conv → conv → dense
would be one linear function of the input, however many layers there are. In the notebook,
about half of the conv outputs are negative and become 0.

### 3. Max pooling

$$\text{out}[n,c,i,j] = \max_{0 \le u,v < k} x[n,c,\,is+u,\,js+v]$$

With k = s = 2, H and W are halved. Rounding is down: a last odd row or column is dropped, as in
PyTorch. Pooling has **no parameters** and works on each channel separately.

It reduces the computation of later layers, and it lets a feature shift by a pixel without
changing the output much. It also widens the receptive field of later layers: after one pooling,
a 3 × 3 filter covers 8 × 8 input pixels in this network.

### 4. Flatten

(N, C, H, W) → (N, C·H·W). Only the shape changes. The order is channel, then row, then column
(NumPy's default, the same as `torch.flatten(x, 1)`). Each dense weight belongs to one position in
this vector, so the order must match between the code that trains the weights and the code that
uses them.

### 5. Dense (fully connected) layer

$$z[n,k] = b[k] + \sum_{f} x[n,f]\, w[k,f] \qquad\text{i.e.}\qquad Z = X W^\top + b$$

Every output is connected to every input. Here the layer takes 16 384 inputs to 3 logits, so it
has 3 × 16 384 + 3 = 49 155 parameters. That is 97 % of the network's 50 547.

### 6. Softmax

$$p_k = \frac{e^{z_k}}{\sum_j e^{z_j}}$$

The outputs are positive and sum to 1. **Stability:** the row maximum m is subtracted first.
Because $e^{z_k - m} / \sum_j e^{z_j - m}$ equals the original fraction, the result is the same,
but `exp` can no longer overflow. Without the shift, a logit of 1000 gives `inf / inf = nan`. A
test checks this case.

### 7. Cross-entropy loss

For one sample with true class y:

$$L = -\log p_y = -z_y + \log\sum_j e^{z_j}$$

The batch loss is the mean over samples. Only the probability of the true class enters: L = 0
when p_y = 1, and L grows without bound as p_y approaches 0. A uniform guess over 3 classes gives
ln 3 ≈ 1.0986.

**Implementation decision:** `cross_entropy` takes logits, not probabilities, and uses the right-
hand form above, with the same max shift (*log-sum-exp*). Taking log of an already-computed
softmax can give log(0) = −∞ when a probability underflows to 0. PyTorch's `F.cross_entropy` also
takes logits, which makes the comparison direct.

## The demonstration network

| Stage | Operation | Output shape (one 128 px colour image) | Parameters |
|---|---|---|---|
| input | | (1, 3, 128, 128) | |
| conv1 | 8 filters 3 × 3 × 3, s = 1, p = 1 | (1, 8, 128, 128) | 8·3·9 + 8 = 224 |
| relu1 | | (1, 8, 128, 128) | |
| pool1 | max 2 × 2, s = 2 | (1, 8, 64, 64) | |
| conv2 | 16 filters 3 × 3 × 8, s = 1, p = 1 | (1, 16, 64, 64) | 16·8·9 + 16 = 1 168 |
| relu2 | | (1, 16, 64, 64) | |
| pool2 | max 2 × 2, s = 2 | (1, 16, 32, 32) | |
| flat | | (1, 16 384) | |
| logits | dense 16 384 → 3 | (1, 3) | 49 155 |
| probs | softmax | (1, 3) | |
| loss | cross-entropy | scalar | |

The network is kept small on purpose. Part A is about the computation, not accuracy. The Part B
architectures are designed separately.

**Initialisation:** weights are drawn from N(0, 2/fan_in) (He initialisation), where fan_in is the
number of inputs to one output (C_in·k·k for conv, F for dense). With ReLU, about half the
activations become 0, and the factor 2 makes up for that, so activations keep a similar scale
from layer to layer. Biases start at 0. The seed is fixed, so every run gives the same numbers.

## How correctness was checked

`tests/test_numpy_cnn.py`, 18 tests, run with
`.venv\Scripts\python.exe -m unittest tests.test_numpy_cnn -v`:

1. **Examples small enough to check by hand**, one per operation, independent of PyTorch. For
   example, a 3 × 3 input with the filter [[1, 0], [0, −1]] and bias 10 gives 6 at every position.
2. **Comparison with `torch.nn.functional`** in float64 on random inputs (tolerance 1e-10
   relative): conv2d with several sizes, strides, paddings and odd shapes; ReLU; max pooling on
   odd sizes; flatten; linear; softmax with extreme logits; cross-entropy, both mean and per
   sample.
3. **The whole network against the same network in PyTorch**, plus the expected shape at every
   stage for a 128 px input.
4. **Do the tests catch mistakes?** Two deliberate bugs were introduced temporarily (a flipped
   filter, and a softmax without the max shift). 7 tests failed. The code was then restored.

On the real leaf in the notebook, NumPy and PyTorch differ by at most about 4e-15. That is
floating-point rounding.

## Limitations

- The loop-based convolution is slow: about 0.7 s per image for this network, which is far too
  slow to train with. Training uses PyTorch (Part B).
- Only the forward pass is implemented: no gradients and no backpropagation, as Part A requires.
- Square filters only; no dilation or groups.
- The demonstration image's label (Cordate, *Bixa orellana* IL085-01) is AI-reviewed and not yet
  human-verified. Only the loss value depends on it.

## Authorship

Claude Code (AI) wrote the code, tests, notebook and this document, at the student's request,
with explanations meant for the student to review and be able to reproduce. Any statement that
the student has reviewed or can explain this material should be added by the student after
doing so.
