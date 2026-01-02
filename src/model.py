import torch.nn as nn
from src.embeddings import Embeddings
from src.transformer_block import TransformerBlock

class GPT(nn.Module):
    def __init__(self, vocab_size, embed_dim, block_size, num_layers, num_heads):
        super().__init__()
        
        self.embed = Embeddings(vocab_size, embed_dim, block_size)
        self.blocks = nn.Sequential(
            *[TransformerBlock(embed_dim, num_heads, block_size)
              for _ in range(num_layers)]
        )
        
        self.ln = nn.LayerNorm(embed_dim)
        self.fc = nn.Linear(embed_dim, vocab_size)
        
    def forward(self, x):
        x = self.embed(x)
        x = self.blocks(x)
        x = self.ln(x)
        return self.fc(x)