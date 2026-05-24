from sklearn.datasets import fetch_20newsgroups
import pandas as pd
import random
import os

class DataFactory:
    def __init__(self):
        self.datasets = {}

    def load_20newsgroups(self, n_samples=50):
        print(f"Loading {n_samples} samples from 20 Newsgroups...")
        newsgroups = fetch_20newsgroups(subset='all', remove=('headers', 'footers', 'quotes'))
        samples = random.sample(list(zip(newsgroups.data, newsgroups.target_names[newsgroups.target])), n_samples)
        
        data = []
        for content, label in samples:
            if len(content.strip()) > 100:
                data.append({'content': content, 'ground_truth': label, 'source': '20 Newsgroups'})
        
        return data

    def load_imdb_reviews(self, n_samples=50):
        # Using a simplified version or a local mock if datasets are too large
        # For actual implementation, one would use 'datasets' library from HF
        print(f"Generating {n_samples} simulated IMDb reviews...")
        reviews = [
            ("This movie was fantastic, the acting was superb!", "Positive"),
            ("Terrible waste of time. I hated every minute.", "Negative"),
            ("A masterpiece of modern cinema.", "Positive"),
            ("Boring and predictable plot.", "Negative")
        ]
        
        data = []
        for _ in range(n_samples):
            content, label = random.choice(reviews)
            data.append({'content': content, 'ground_truth': label, 'source': 'IMDb'})
        return data

    def load_abc_news(self, n_samples=50):
        print(f"Generating {n_samples} simulated ABC News headlines...")
        headlines = [
            ("Government announces new climate policy change", "Politics"),
            ("Local sports team wins championship title", "Sports"),
            ("Tech giant releases new smartphone model", "Technology"),
            ("Stock market hits record high after earnings report", "Finance")
        ]
        
        data = []
        for _ in range(n_samples):
            content, label = random.choice(headlines)
            data.append({'content': content, 'ground_truth': label, 'source': 'ABC News'})
        return data

    def generate_all_datasets(self, n_per_dataset=20):
        all_data = []
        all_data.extend(self.load_20newsgroups(n_per_dataset))
        all_data.extend(self.load_imdb_reviews(n_per_dataset))
        all_data.extend(self.load_abc_news(n_per_dataset))
        return all_data

    def save_to_pseudo_files(self, data, target_dir="simulated_files"):
        if not os.path.exists(target_dir):
            os.makedirs(target_dir)
            
        for i, item in enumerate(data):
            filename = f"file_{i}_{item['source'].replace(' ', '_')}.txt"
            with open(os.path.join(target_dir, filename), 'w', encoding='utf-8') as f:
                f.write(item['content'])
        print(f"Saved {len(data)} pseudo-files to {target_dir}")

if __name__ == "__main__":
    factory = DataFactory()
    data = factory.generate_all_datasets(5)
    factory.save_to_pseudo_files(data)
