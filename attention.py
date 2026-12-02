import numpy as np
import matplotlib.pyplot as plt

class Attention:
    def __init__(self, seq, att_dim):
        self.seq = np.asarray(seq, dtype=float)
        self.seq_len, self.emb_dim = self.seq.shape
        self.att_dim = att_dim

        self.Wq = np.random.randn(self.emb_dim, att_dim) * 0.01
        self.Wk = np.random.randn(self.emb_dim, att_dim) * 0.01
        self.Wv = np.random.randn(self.emb_dim, att_dim) * 0.01

    @staticmethod
    def softmax(x):
        exp_x = np.exp(x - np.max(x, axis=-1, keepdims=True))
        return exp_x / np.sum(exp_x, axis=-1, keepdims=True)

    def forward(self, mode="cosine", temperature=1.0):
        Q = self.seq @ self.Wq
        K = self.seq @ self.Wk
        V = self.seq @ self.Wv

        if mode == "cosine":
            q_norm = Q / np.maximum(np.linalg.norm(Q, axis=-1, keepdims=True), 1e-8)
            k_norm = K / np.maximum(np.linalg.norm(K, axis=-1, keepdims=True), 1e-8)
            scores = (q_norm @ k_norm.T) * temperature
        elif mode == "scaled_dot":
            scores = (Q @ K.T) / np.sqrt(self.att_dim)
        else:
            raise ValueError("mode must be 'scaled_dot' or 'cosine'")

        weights = self.softmax(scores)
        output = weights @ V
        return output, weights


np.random.seed(42)
seq = np.random.randn(4, 8)

attn = Attention(seq, att_dim=6)
output, weights = attn.forward(mode="cosine")

print("Attention Weights (4x4):\n", np.round(weights, 4))
print("\nOutput Matrix (4x6):\n", np.round(output, 4))