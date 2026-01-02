import torch
import torch.nn as nn

class Embeddings(nn.Module):
    def __init__(self, vocab_size, embed_dim, block_size):
        super().__init__()
        self.token = nn.Embedding(vocab_size, embed_dim)
        self.position = nn.Embedding(block_size, embed_dim)
        
    def forward(self, x):
        B, T = x.shape
        pos = torch.arange(T, device=x.device)
        return self.token(x) + self.position(pos)