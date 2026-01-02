class CharTokenizer:
    def __init__(self, text):
        self.vocab = sorted(set(text))
        self.vocab_size = len(self.vocab)
        
        self.stoi = {ch: i for i, ch in enumerate(self.vocab)}
        self.itos = {i: ch for ch, i in self.stoi.items()}
        
    def encode(self, text):
        return [self.stoi[c] for c in text]
    
    def decode(self, tokens):
        return ''.join([self.itos[t] for t in tokens])
    