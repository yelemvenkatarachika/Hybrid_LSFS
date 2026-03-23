import os
import random
import re
import sys
import PyPDF2
import docx
import zipfile
import shutil

def add_noise(text):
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

def read_file_content(filepath):
    ext = os.path.splitext(filepath)[1].lower()
    text = ""
    try:
        if ext == '.txt':
            with open(filepath, 'r', encoding='utf-8', errors='ignore') as f:
                text = f.read()
        elif ext == '.pdf':
            with open(filepath, 'rb') as f:
                reader = PyPDF2.PdfReader(f)
                for page in reader.pages:
                    extracted = page.extract_text()
                    if extracted:
                        text += extracted + " "
        elif ext == '.docx':
            doc = docx.Document(filepath)
            for para in doc.paragraphs:
                text += para.text + " "
    except Exception:
        pass
    return text.strip()

def load_user_folder():
    sys.stdout.flush()
    try:
        folder_path = input("Enter folder path or .zip file containing files: ").strip()
    except EOFError:
        folder_path = ""
        
    # Remove quotes if path was dragged and dropped into terminal
    folder_path = folder_path.strip('"\'')
    
    # Handle ZIP archives natively
    extract_dir = None
    if folder_path.lower().endswith('.zip') and os.path.isfile(folder_path):
        extract_dir = os.path.join(os.getcwd(), 'temp_extracted_dataset')
        os.makedirs(extract_dir, exist_ok=True)
        try:
            with zipfile.ZipFile(folder_path, 'r') as zip_ref:
                zip_ref.extractall(extract_dir)
            folder_path = extract_dir
        except Exception:
            print("Failed to extract ZIP archive.")
            return {}
            
    if not folder_path or not os.path.exists(folder_path) or not os.path.isdir(folder_path):
        print("Invalid folder path. Generating empty file system.")
        if extract_dir and os.path.exists(extract_dir):
            shutil.rmtree(extract_dir, ignore_errors=True)
        return {}
        
    file_system = {}
    valid_exts = {'.txt', '.pdf', '.docx'}
    
    # Internal ID mapping File_1, File_2...
    count = 1
    for root, _, files in os.walk(folder_path):
        for file in files:
            if os.path.splitext(file)[1].lower() in valid_exts:
                filepath = os.path.join(root, file)
                content = read_file_content(filepath)
                if len(content.split()) > 5: # exclude very short or empty files
                    internal_id = f"File_{count}"
                    file_system[internal_id] = {'original_name': file, 'content': content}
                    count += 1
                    
    print("\n[FILE LISTING]")
    for fid, data in file_system.items():
        snippet = data['content'][:80].replace('\n', ' ') + "..."
        print(f"{fid} ({data['original_name']}) -> \"{snippet}\"")
        
    # Cleanup temp extracted directory
    if extract_dir and os.path.exists(extract_dir):
        try:
            shutil.rmtree(extract_dir, ignore_errors=True)
        except Exception:
            pass
            
    return file_system

def generate_ml_pairs(file_system, num_samples=100):
    # Generates synthetic labeled pairs from the user-provided files for ML evaluation
    texts = [data['content'] for data in file_system.values()]
    if not texts:
        return [], []
        
    pairs = []
    labels = []
    
    # Positive pairs: Original text + synthetic duplicate
    pos_samples = min(num_samples // 2, len(texts))
    for text in texts[:pos_samples]:
        pairs.append((text, add_noise(text)))
        labels.append(1)
        
    # Negative pairs: Completely different texts
    neg_samples_needed = pos_samples
    neg_count = 0
    
    if len(texts) >= 2:
        # try random pairs
        attempts = 0
        while neg_count < neg_samples_needed and attempts < 1000:
            idx1, idx2 = random.sample(range(len(texts)), 2)
            # just pair them
            pairs.append((texts[idx1], texts[idx2]))
            labels.append(0)
            neg_count += 1
            attempts += 1
            
    combined = list(zip(pairs, labels))
    random.shuffle(combined)
    if combined:
        pairs, labels = zip(*combined)
    else:
        pairs, labels = [], []
    return list(pairs), list(labels)
