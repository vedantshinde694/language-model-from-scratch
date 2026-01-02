import random

topics = [
    "artificial intelligence",
    "machine learning",
    "deep learning",
    "neural networks",
    "natural language processing",
    "transformer architectures",
    "self attention mechanisms",
    "language modeling",
    "optimization algorithms",
    "gradient descent",
    "probability theory",
    "linear algebra",
    "model generalization",
    "training stability",
    "data representation",
    "feature learning",
    "supervised learning",
    "unsupervised learning",
    "sequence modeling",
    "autoregressive models"
]

sentence_templates = [
    "The field of {} focuses on building systems that learn from data.",
    "{} plays a critical role in modern artificial intelligence systems.",
    "Researchers study {} to improve model performance and efficiency.",
    "{} relies on mathematical foundations such as probability and linear algebra.",
    "Advances in {} have transformed the way machines process information.",
    "Understanding {} is essential for building reliable learning systems.",
    "{} enables models to capture complex patterns in large datasets.",
    "Modern applications depend heavily on progress in {}.",
    "{} continues to evolve with new architectures and optimization methods.",
    "Practical implementations of {} require careful engineering decisions."
]

def generate_paragraph():
    paragraph = []
    for _ in range(random.randint(5, 8)):
        topic = random.choice(topics)
        template = random.choice(sentence_templates)
        paragraph.append(template.format(topic))
    return " ".join(paragraph)

def generate_corpus(target_words=50000):
    corpus = []
    word_count = 0

    while word_count < target_words:
        paragraph = generate_paragraph()
        corpus.append(paragraph)
        word_count += len(paragraph.split())

    return "\n\n".join(corpus)

if __name__ == "__main__":
    text = generate_corpus(50000)
    with open("data/corpus.txt", "w", encoding="utf-8") as f:
        f.write(text)

    print("Generated corpus with ~50,000 words")
