import torch
import torch.nn as nn
from src.tokenizer import CharTokenizer
from src.dataset import LMDataset
from src.model import GPT

device = "cuda" if torch.cuda.is_available() else "cpu"

text = open("data/corpus.txt").read()
tokenizer = CharTokenizer(text)
data = tokenizer.encode(text)

dataset = LMDataset(data, block_size=64)
loader = torch.utils.data.DataLoader(dataset, batch_size=64, shuffle=True)

model = GPT(
    vocab_size=tokenizer.vocab_size,
    embed_dim=256,
    block_size=64,
    num_layers=6,
    num_heads=8
).to(device)

optimizer = torch.optim.AdamW(model.parameters(), lr=3e-4)
loss_fn = nn.CrossEntropyLoss()

for epoch in range(20):
    for x, y in loader:
        x, y = x.to(device), y.to(device)
        
        logits = model(x)
        loss = loss_fn(logits.view(-1, tokenizer.vocab_size), 
                       y.view(-1))
        optimizer.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        
    print(f"Epoch {epoch} | Loss {loss.item():.4f}")