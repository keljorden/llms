import numpy as np
import matplotlib.pyplot as plt

class Attention:
    def __init__(self, seq, att_dim):
        self.seq = np.asarray(seq, dtype=float)
        self.seq_len, self.emb_dim = self.seq.shape
        self.att_dim = att_dim

        scale = np.sqrt(1.0 / self.emb_dim)
        self.Wq = np.random.randn(self.emb_dim, att_dim) * scale
        self.Wk = np.random.randn(self.emb_dim, att_dim) * scale
        self.Wv = np.random.randn(self.emb_dim, att_dim) * scale

    @staticmethod
    def softmax(x):
        exp_x = np.exp(x - np.max(x, axis=-1, keepdims=True))
        return exp_x / np.sum(exp_x, axis=-1, keepdims=True)

    def forward(self, temperature=1.0):
        Q = self.seq @ self.Wq
        K = self.seq @ self.Wk
        V = self.seq @ self.Wv

        scores = (Q @ K.T) / np.sqrt(self.att_dim)

        weights = self.softmax(scores)
        output = weights @ V
        return output, weights


def plot_attention(weights, tokens, title="Self-Attention Weights"):
    fig, ax = plt.subplots(figsize=(6, 5))
    im = ax.imshow(weights, cmap="Blues", vmin=0, vmax=1)

    ax.set_xticks(range(len(tokens)))
    ax.set_yticks(range(len(tokens)))
    ax.set_xticklabels(tokens)
    ax.set_yticklabels(tokens)
    ax.set_xlabel("Keys (Attended To)")
    ax.set_ylabel("Queries (Current Token)")
    ax.set_title(title)

    for i in range(len(tokens)):
        for j in range(len(tokens)):
            val = weights[i, j]
            text_color = "white" if val > 0.5 else "black"
            ax.text(j, i, f"{val:.2f}", ha="center", va="center", color=text_color)

    fig.colorbar(im, ax=ax, label="Attention Weight")
    plt.tight_layout()
    plt.show()


np.random.seed(42)
tokens = ["The", "cat", "sat", "down"]
seq = np.random.randn(len(tokens), 8)

attn = Attention(seq, att_dim=6)
output, weights = attn.forward( temperature=1.0)

plot_attention(weights, tokens)