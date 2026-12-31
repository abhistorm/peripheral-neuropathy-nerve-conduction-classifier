"""Multilayer perceptron in pure NumPy: hand-derived backprop + Adam.

No autograd, no sklearn, no PyTorch.  The gradient check in the test suite
verifies the analytic gradients against central finite differences.
"""

from __future__ import annotations

import numpy as np


def softmax(logits: np.ndarray) -> np.ndarray:
    shifted = logits - logits.max(axis=1, keepdims=True)
    exp = np.exp(shifted)
    return exp / exp.sum(axis=1, keepdims=True)


class MLPClassifier:
    """ReLU MLP with softmax cross-entropy, L2 penalty and Adam updates."""

    def __init__(self, input_dim: int, hidden_dims: tuple[int, ...] = (64, 32),
                 n_classes: int = 4, l2: float = 1e-4, seed: int = 42):
        rng = np.random.default_rng(seed)
        dims = [input_dim, *hidden_dims, n_classes]
        self.weights: list[np.ndarray] = []
        self.biases: list[np.ndarray] = []
        for fan_in, fan_out in zip(dims[:-1], dims[1:]):
            # He initialisation for ReLU layers.
            self.weights.append(
                rng.normal(0.0, np.sqrt(2.0 / fan_in), size=(fan_in, fan_out)))
            self.biases.append(np.zeros(fan_out))
        self.n_classes = n_classes
        self.l2 = l2
        self._adam_m_w = [np.zeros_like(w) for w in self.weights]
        self._adam_v_w = [np.zeros_like(w) for w in self.weights]
        self._adam_m_b = [np.zeros_like(b) for b in self.biases]
        self._adam_v_b = [np.zeros_like(b) for b in self.biases]
        self._step = 0
        # Standardisation statistics, fitted on the training split only.
        self.mean_: np.ndarray | None = None
        self.std_: np.ndarray | None = None
        self.history_: dict[str, list[float]] = {
            "train_loss": [], "train_acc": [], "val_loss": [], "val_acc": []}

    # -- forward / backward -------------------------------------------------
    def _forward(self, X: np.ndarray) -> tuple[np.ndarray, list[np.ndarray], list[np.ndarray]]:
        activations = [X]
        pre_activations: list[np.ndarray] = []
        h = X
        for W, b in zip(self.weights[:-1], self.biases[:-1]):
            z = h @ W + b
            pre_activations.append(z)
            h = np.maximum(z, 0.0)
            activations.append(h)
        logits = h @ self.weights[-1] + self.biases[-1]
        return logits, activations, pre_activations

    def loss_and_grads(self, X: np.ndarray, y: np.ndarray
                       ) -> tuple[float, list[np.ndarray], list[np.ndarray]]:
        """Mean cross-entropy (+ L2) and its exact gradients."""
        n = len(X)
        logits, activations, pre = self._forward(X)
        probs = softmax(logits)
        eps = 1e-12
        loss = -float(np.mean(np.log(probs[np.arange(n), y] + eps)))
        loss += 0.5 * self.l2 * sum(float(np.sum(W ** 2)) for W in self.weights)

        delta = probs.copy()
        delta[np.arange(n), y] -= 1.0
        delta /= n
        grad_w: list[np.ndarray] = [np.zeros_like(W) for W in self.weights]
        grad_b: list[np.ndarray] = [np.zeros_like(b) for b in self.biases]
        for layer in reversed(range(len(self.weights))):
            grad_w[layer] = activations[layer].T @ delta + self.l2 * self.weights[layer]
            grad_b[layer] = delta.sum(axis=0)
            if layer > 0:
                delta = (delta @ self.weights[layer].T) * (pre[layer - 1] > 0)
        return loss, grad_w, grad_b

    def _adam_update(self, grad_w, grad_b, lr: float,
                     beta1: float = 0.9, beta2: float = 0.999,
                     eps: float = 1e-8) -> None:
        self._step += 1
        t = self._step
        for i in range(len(self.weights)):
            for param, grad, m, v in (
                    (self.weights[i], grad_w[i], self._adam_m_w[i], self._adam_v_w[i]),
                    (self.biases[i], grad_b[i], self._adam_m_b[i], self._adam_v_b[i])):
                m *= beta1
                m += (1 - beta1) * grad
                v *= beta2
                v += (1 - beta2) * grad ** 2
                m_hat = m / (1 - beta1 ** t)
                v_hat = v / (1 - beta2 ** t)
                param -= lr * m_hat / (np.sqrt(v_hat) + eps)

    # -- training ------------------------------------------------------------
    def fit(self, X: np.ndarray, y: np.ndarray,
            X_val: np.ndarray | None = None, y_val: np.ndarray | None = None,
            epochs: int = 80, batch_size: int = 64, lr: float = 3e-3,
            seed: int = 42) -> "MLPClassifier":
        self.mean_ = X.mean(axis=0)
        self.std_ = X.std(axis=0)
        self.std_[self.std_ < 1e-8] = 1.0
        Xs = self._standardise(X)
        rng = np.random.default_rng(seed)
        n = len(Xs)
        for _ in range(epochs):
            order = rng.permutation(n)
            for start in range(0, n, batch_size):
                idx = order[start:start + batch_size]
                _, gw, gb = self.loss_and_grads(Xs[idx], y[idx])
                self._adam_update(gw, gb, lr)
            train_loss, _, _ = self.loss_and_grads(Xs, y)
            self.history_["train_loss"].append(train_loss)
            self.history_["train_acc"].append(
                float(np.mean(self.predict(X) == y)))
            if X_val is not None and y_val is not None:
                val_loss, _, _ = self.loss_and_grads(self._standardise(X_val), y_val)
                self.history_["val_loss"].append(val_loss)
                self.history_["val_acc"].append(
                    float(np.mean(self.predict(X_val) == y_val)))
        return self

    def _standardise(self, X: np.ndarray) -> np.ndarray:
        if self.mean_ is None or self.std_ is None:
            return X.astype(float)
        return (X - self.mean_) / self.std_

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        logits, _, _ = self._forward(self._standardise(np.asarray(X, dtype=float)))
        return softmax(logits)

    def predict(self, X: np.ndarray) -> np.ndarray:
        return np.argmax(self.predict_proba(X), axis=1)

    def count_parameters(self) -> int:
        return int(sum(W.size + b.size
                       for W, b in zip(self.weights, self.biases)))
