from sklearn.datasets import fetch_20newsgroups
import random
import re

def add_noise(text):
    # Sentence shuffling
    sentences = re.split(r'(?<=[.!?]) +', text)
    if len(sentences) > 1:
        random.shuffle(sentences)
    text = " ".join(sentences)
    
    words = text.split()
    if len(words) > 5:
        # Drop a random word
        words.pop(random.randint(0, len(words) - 1))
        # Swap two random words if enough words
        if len(words) > 2:
            idx1, idx2 = random.randint(0, len(words) - 1), random.randint(0, len(words) - 1)
            words[idx1], words[idx2] = words[idx2], words[idx1]
    return " ".join(words)

def load_and_generate_pairs(num_samples=200):
    print("Loading 20 newsgroups dataset...")
    # Fetch a small subset to keep it fast
    newsgroups = fetch_20newsgroups(subset='train', remove=('headers', 'footers', 'quotes'))
    
    # Filter out very short texts
    valid_indices = [i for i, t in enumerate(newsgroups.data) if len(t.split()) > 10]
    
    pairs = []
    labels = []
    
    # Generate positive pairs (duplicates with noise)
    pos_samples = min(num_samples // 2, len(valid_indices))
    pos_indices = valid_indices[:pos_samples]
    
    for idx in pos_indices:
        text = newsgroups.data[idx]
        pairs.append((text, add_noise(text)))
        labels.append(1)
        
    # Generate negative pairs (non-duplicates from different categories)
    neg_samples_needed = pos_samples
    neg_count = 0
    
    # Use remaining indices for negative pairs
    rem_indices = valid_indices[pos_samples:]
    
    while neg_count < neg_samples_needed and len(rem_indices) >= 2:
        idx1, idx2 = random.sample(rem_indices, 2)
        
        # Ensure they are from different categories
        if newsgroups.target[idx1] != newsgroups.target[idx2]:
            pairs.append((newsgroups.data[idx1], newsgroups.data[idx2]))
            labels.append(0)
            neg_count += 1
            
            # Remove used indices
            if idx1 in rem_indices: rem_indices.remove(idx1)
            if idx2 in rem_indices: rem_indices.remove(idx2)
            
    # Shuffle the dataset
    combined = list(zip(pairs, labels))
    random.shuffle(combined)
    pairs, labels = zip(*combined)
    return list(pairs), list(labels)

def load_file_system_and_pairs(num_samples=200):
    pairs, labels = load_and_generate_pairs(num_samples)
    
    # Build unique file system
    unique_texts = []
    seen = set()
    for pair in pairs:
        for text in pair:
            if text not in seen:
                seen.add(text)
                unique_texts.append(text)
                
    # Assign physical filenames
    file_system = {f"File_{i+1}.txt": text for i, text in enumerate(unique_texts)}
    
    print(f"\n[FILE SYSTEM VIEW] Loaded {len(file_system)} total unique files from dataset.")
    for fname, text in list(file_system.items())[:5]:
        snippet = text[:60].replace('\n', ' ') + "..."
        print(f"  {fname} \t-> \"{snippet}\"")
    print("  ... (showing first 5 files)\n")
    
    return file_system, pairs, labels
