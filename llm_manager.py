import ollama
from transformers import pipeline
import torch
import time

class LLMManager:
    def __init__(self):
        self.ollama_models = ["llama3", "mistral", "phi3", "gemma"]
        self.hf_models = {
            "flan-t5": "google/flan-t5-base",
            "mistral-7b": "mistralai/Mistral-7B-Instruct-v0.1",
            "mini-lm": "sentence-transformers/all-MiniLM-L6-v2",
            "bart-summarizer": "facebook/bart-large-cnn"
        }
        self.hf_pipelines = {}

    def get_ollama_response(self, model, prompt):
        start_time = time.time()
        try:
            response = ollama.chat(model=model, messages=[{'role': 'user', 'content': prompt}])
            latency = time.time() - start_time
            return response['message']['content'], latency
        except Exception as e:
            return f"Error: {str(e)}", 0

    def get_hf_response(self, model_key, prompt, task="text2text-generation"):
        if model_key not in self.hf_pipelines:
            model_id = self.hf_models.get(model_key)
            if not model_id:
                return "Model not found", 0
            
            # Use GPU if available
            device = 0 if torch.cuda.is_available() else -1
            self.hf_pipelines[model_key] = pipeline(task, model=model_id, device=device)
        
        start_time = time.time()
        try:
            result = self.hf_pipelines[model_key](prompt)
            latency = time.time() - start_time
            
            if task == "summarization":
                return result[0]['summary_text'], latency
            elif task == "text2text-generation" or task == "text-generation":
                return result[0]['generated_text'], latency
            else:
                return str(result), latency
        except Exception as e:
            return f"Error: {str(e)}", 0

    def generate_label(self, model_type, model_name, text):
        prompt = f"Generate a short, 2-3 word semantic label for the following text. Output ONLY the label:\n\n{text[:500]}"
        if model_type == "ollama":
            return self.get_ollama_response(model_name, prompt)
        else:
            # Simplified task mapping
            task = "text-generation" if "mistral" in model_name else "text2text-generation"
            return self.get_hf_response(model_name, prompt, task=task)

    def summarize_document(self, model_type, model_name, text):
        prompt = f"Summarize the following text in 2 sentences:\n\n{text[:1000]}"
        if model_type == "ollama":
            return self.get_ollama_response(model_name, prompt)
        else:
            return self.get_hf_response(model_name, text[:1000], task="summarization")

    def natural_language_query(self, model_type, model_name, query, context):
        prompt = f"Based on the following document context, answer the query: {query}\n\nContext: {context[:1000]}"
        if model_type == "ollama":
            return self.get_ollama_response(model_name, prompt)
        else:
            task = "text-generation" if "mistral" in model_name else "text2text-generation"
            return self.get_hf_response(model_name, prompt, task=task)

if __name__ == "__main__":
    # Quick test
    manager = LLMManager()
    print("Testing LLM Manager...")
    # response, latency = manager.generate_label("ollama", "phi3", "This is a document about quantum computing and its future applications in cryptography.")
    # print(f"Label: {response} (Latency: {latency:.2f}s)")
