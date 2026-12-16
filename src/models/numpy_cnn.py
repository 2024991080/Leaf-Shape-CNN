"""Part A: the forward pass of a small CNN, written with NumPy only.

Nothing here learns. The point is to show, step by step, what a CNN computes when an
image goes in and class probabilities come out. Training (Part B) is done in PyTorch.

Conventions (the same as PyTorch, so results can be compared number for number):
    images and feature maps   (N, C, H, W)   batch, channels, height, width
    convolution weights       (C_out, C_in, k, k)
    dense weights             (out_features, in_features)
    class indices             0 = Ovate, 1 = Lanceolate, 2 = Cordate

The loops below follow the mathematical definitions directly. They are slower than
an optimised library but each line maps onto one formula in
docs/part_a_numpy_forward_pass.md.
"""
from __future__ import annotations

import numpy as np

CLASSES = ("Ovate", "Lanceolate", "Cordate")


# ---------------------------------------------------------------- convolution
def conv_output_size(size: int, kernel: int, stride: int = 1, padding: int = 0) -> int:
    """Output length along one axis: floor((size + 2*padding - kernel) / stride) + 1."""
    return (size + 2 * padding - kernel) // stride + 1


def conv2d(x: np.ndarray, w: np.ndarray, b: np.ndarray, stride: int = 1, padding: int = 0) -> np.ndarray:
    """2-D convolution, as used in CNNs (strictly a cross-correlation: the filter is not flipped).

    For every sample n, output channel o and output position (i, j):

        out[n, o, i, j] = b[o] + sum over c, u, v of
                          x_pad[n, c, i*stride + u, j*stride + v] * w[o, c, u, v]

    with c over input channels and u, v over the k x k filter. In words: lay the filter
    on a k x k window of every input channel, multiply element by element, add everything
    up, add the bias. Then slide the window by `stride` and repeat.

    Zero padding adds `padding` rows/columns of zeros around the image first, so a
    3x3 filter with padding 1 keeps H and W unchanged.

    x: (N, C_in, H, W); w: (C_out, C_in, k, k); b: (C_out,)
    returns (N, C_out, H_out, W_out)
    """
    if x.ndim != 4 or w.ndim != 4:
        raise ValueError(f"expected 4-D input and weights, got {x.shape} and {w.shape}")
    n, c_in, h, wd = x.shape
    c_out, c_in_w, k, k2 = w.shape
    if c_in != c_in_w:
        raise ValueError(f"input has {c_in} channels but the filters expect {c_in_w}")
    if k != k2:
        raise ValueError("only square filters are supported")

    xp = np.pad(x, ((0, 0), (0, 0), (padding, padding), (padding, padding)))  # zeros
    h_out = conv_output_size(h, k, stride, padding)
    w_out = conv_output_size(wd, k, stride, padding)
    out = np.empty((n, c_out, h_out, w_out), dtype=np.result_type(x, w))

    for i in range(h_out):
        for j in range(w_out):
            window = xp[:, :, i * stride:i * stride + k, j * stride:j * stride + k]  # (N, C_in, k, k)
            # Multiply the window with every filter and sum over (C_in, k, k):
            # (N, C_in, k, k) . (C_out, C_in, k, k) -> (N, C_out)
            out[:, :, i, j] = np.tensordot(window, w, axes=([1, 2, 3], [1, 2, 3])) + b
    return out


# ---------------------------------------------------------------- activation
def relu(x: np.ndarray) -> np.ndarray:
    """ReLU(z) = max(0, z), element by element. Keeps positive responses, zeroes the rest.

    Without a non-linearity between them, stacked convolutions and dense layers would
    collapse into one linear function.
    """
    return np.maximum(x, 0)


# ---------------------------------------------------------------- pooling
def max_pool2d(x: np.ndarray, kernel: int = 2, stride: int = 2) -> np.ndarray:
    """Max pooling: each output value is the largest value in a kernel x kernel window.

        out[n, c, i, j] = max over u, v < kernel of x[n, c, i*stride + u, j*stride + v]

    Each channel is pooled on its own. With kernel 2 and stride 2, H and W are halved
    (rounded down: a last odd row/column is dropped, as in PyTorch). There are no weights.

    x: (N, C, H, W) -> (N, C, H_out, W_out)
    """
    n, c, h, wd = x.shape
    h_out = conv_output_size(h, kernel, stride)
    w_out = conv_output_size(wd, kernel, stride)
    out = np.empty((n, c, h_out, w_out), dtype=x.dtype)
    for i in range(h_out):
        for j in range(w_out):
            window = x[:, :, i * stride:i * stride + kernel, j * stride:j * stride + kernel]
            out[:, :, i, j] = window.max(axis=(2, 3))
    return out


# ---------------------------------------------------------------- flatten + dense
def flatten(x: np.ndarray) -> np.ndarray:
    """(N, C, H, W) -> (N, C*H*W). Only the shape changes; no value changes.

    Order is channel, then row, then column (NumPy's default C order, the same as
    torch.flatten(x, 1)). The order matters: the dense weights are tied to positions in
    this vector, so a different order would need differently arranged weights.
    """
    return x.reshape(x.shape[0], -1)


def dense(x: np.ndarray, w: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Fully connected layer: z = x W^T + b.

    Each output k is a weighted sum of every input feature: z[n, k] = b[k] + sum_f x[n, f] * w[k, f].

    x: (N, F); w: (K, F); b: (K,) -> (N, K)
    """
    return x @ w.T + b


# ---------------------------------------------------------------- softmax + loss
def softmax(z: np.ndarray) -> np.ndarray:
    """Turn logits into probabilities: p_k = exp(z_k) / sum_j exp(z_j), per row.

    The row maximum is subtracted first. That does not change the result (it cancels in
    the fraction) but keeps exp() from overflowing for large logits.

    z: (N, K) -> (N, K), each row non-negative and summing to 1
    """
    shifted = z - z.max(axis=1, keepdims=True)
    e = np.exp(shifted)
    return e / e.sum(axis=1, keepdims=True)


def log_softmax(z: np.ndarray) -> np.ndarray:
    """log p_k = z_k - log(sum_j exp(z_j)), computed with the same max shift (log-sum-exp)."""
    m = z.max(axis=1, keepdims=True)
    return z - m - np.log(np.exp(z - m).sum(axis=1, keepdims=True))


def cross_entropy(z: np.ndarray, y: np.ndarray, reduction: str = "mean"):
    """Cross-entropy loss from logits: L_n = -log p_{n, y_n}.

    Only the probability given to the true class counts: L = 0 when it is 1, and L grows
    without bound as it approaches 0. It takes logits rather than probabilities, like
    torch.nn.functional.cross_entropy, so it can use log_softmax and never takes log(0).

    z: (N, K) logits; y: (N,) integer class indices
    reduction "mean" -> float averaged over the batch; "none" -> (N,) array
    """
    y = np.asarray(y)
    losses = -log_softmax(z)[np.arange(len(y)), y]
    if reduction == "none":
        return losses
    if reduction == "mean":
        return float(losses.mean())
    raise ValueError(f"unknown reduction {reduction!r}")


# ---------------------------------------------------------------- the network
def init_params(in_channels: int = 3, image_size: int = 128, c1: int = 8, c2: int = 16,
                n_classes: int = 3, seed: int = 0) -> dict[str, np.ndarray]:
    """Random weights for the demonstration network (no training happens in Part A).

    Weights are drawn from N(0, 2 / fan_in) ("He" initialisation, suited to ReLU), so
    the size of the activations stays in a similar range from layer to layer. Biases
    start at 0. With these weights the predictions are meaningless: they only show the
    computation.
    """
    rng = np.random.default_rng(seed)

    def he(shape, fan_in):
        return rng.normal(0.0, np.sqrt(2.0 / fan_in), size=shape)

    flat = c2 * (image_size // 4) ** 2  # two 2x2 poolings halve H and W twice
    return {
        "conv1_w": he((c1, in_channels, 3, 3), in_channels * 9), "conv1_b": np.zeros(c1),
        "conv2_w": he((c2, c1, 3, 3), c1 * 9), "conv2_b": np.zeros(c2),
        "fc_w": he((n_classes, flat), flat), "fc_b": np.zeros(n_classes),
    }


def forward(x: np.ndarray, params: dict[str, np.ndarray], y: np.ndarray | None = None) -> dict:
    """Run the whole network and keep every intermediate result.

        input (N, C, 128, 128)
        conv1 3x3, pad 1 -> ReLU -> max-pool 2   (N, 8, 64, 64)
        conv2 3x3, pad 1 -> ReLU -> max-pool 2   (N, 16, 32, 32)
        flatten                                  (N, 16384)
        dense                                    (N, 3)  logits
        softmax                                  (N, 3)  probabilities
        cross-entropy with labels y              scalar  (only if y is given)

    Returns a dict from stage name to array, in order, so each stage can be inspected.
    """
    if x.ndim != 4:
        raise ValueError(f"expected (N, C, H, W), got shape {x.shape}; add a batch axis with x[None]")
    out = {"input": x}
    out["conv1"] = conv2d(x, params["conv1_w"], params["conv1_b"], stride=1, padding=1)
    out["relu1"] = relu(out["conv1"])
    out["pool1"] = max_pool2d(out["relu1"], 2, 2)
    out["conv2"] = conv2d(out["pool1"], params["conv2_w"], params["conv2_b"], stride=1, padding=1)
    out["relu2"] = relu(out["conv2"])
    out["pool2"] = max_pool2d(out["relu2"], 2, 2)
    out["flat"] = flatten(out["pool2"])
    out["logits"] = dense(out["flat"], params["fc_w"], params["fc_b"])
    out["probs"] = softmax(out["logits"])
    if y is not None:
        out["loss"] = cross_entropy(out["logits"], y)
    return out


def describe(out: dict) -> str:
    """One line per stage: name, shape, and value range. Useful for printing in the notebook."""
    lines = []
    for name, v in out.items():
        if np.isscalar(v) or np.ndim(v) == 0:
            lines.append(f"{name:<7} scalar          {float(v):.4f}")
        else:
            lines.append(f"{name:<7} {str(tuple(v.shape)):<18} min {v.min():9.4f}  max {v.max():9.4f}")
    return "\n".join(lines)
