import torch

def generate(model, tokenizer, prompt, max_new_tokens=200):
    model.eval()
    tokens = tokenizer.encode(prompt)
    tokens = torch.tensor(tokens, dtype=torch.long).unsqueeze(0)
    
    for _ in range(max_new_tokens):
        logits = model(tokens)
        probs = torch.softmax(logits[:, -1, :], dim=-1)
        next_token = torch.multinomial(probs, 1)
        tokens = torch.cat([tokens, next_token], dim=1)
        
        return tokenizer.decode(tokens[0].tolist())
    