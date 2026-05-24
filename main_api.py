from fastapi import FastAPI, UploadFile, File, Form, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
import os
import shutil
import PyPDF2
import docx
from typing import List
from llm_manager import LLMManager
from data_factory import DataFactory
from evaluator import Evaluator
from vis_engine import VisEngine
from router import LLMRouter
import json

app = FastAPI(title="LSFS API")

# Enable CORS
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Initialize components
llm_manager = LLMManager()
data_factory = DataFactory()
evaluator = Evaluator()
vis_engine = VisEngine()
router = LLMRouter()

# Serve static files for graphs
if not os.path.exists("static"):
    os.makedirs("static")
app.mount("/static", StaticFiles(directory="static"), name="static")

def extract_text(file_content, filename):
    ext = os.path.splitext(filename)[1].lower()
    text = ""
    try:
        if ext == '.txt':
            text = file_content.decode('utf-8', errors='ignore')
        elif ext == '.pdf':
            from io import BytesIO
            reader = PyPDF2.PdfReader(BytesIO(file_content))
            for page in reader.pages:
                text += page.extract_text() + "\n"
        elif ext == '.docx':
            from io import BytesIO
            doc = docx.Document(BytesIO(file_content))
            for para in doc.paragraphs:
                text += para.text + "\n"
    except Exception as e:
        print(f"Error extracting text from {filename}: {e}")
    return text.strip()

@app.get("/api/models")
async def get_models():
    return {
        "ollama": llm_manager.ollama_models,
        "huggingface": list(llm_manager.hf_models.keys())
    }

@app.post("/api/upload")
async def upload_files(
    files: List[UploadFile] = File(...),
    model_type: str = Form(...),
    model_name: str = Form(...)
):
    results = []
    for file in files:
        content = await file.read()
        text = extract_text(content, file.filename)
        if not text:
            continue
            
        label, latency = llm_manager.generate_label(model_type, model_name, text)
        summary, _ = llm_manager.summarize_document(model_type, model_name, text)
        
        evaluator.log_result(
            model_name, "labeling", text[:100], "Simulated GT", label, latency, evaluator.get_memory_usage()
        )
        
        results.append({
            "filename": file.filename,
            "label": label,
            "summary": summary,
            "latency": latency
        })
    return {"results": results}

@app.post("/api/evaluate")
async def run_evaluation(n_samples: int = 5):
    datasets = data_factory.generate_all_datasets(n_per_dataset=n_samples)
    models = [
        ("ollama", "llama3"), ("ollama", "phi3"),
        ("huggingface", "flan-t5"), ("huggingface", "bart-summarizer")
    ]
    
    for m_type, m_name in models:
        for item in datasets:
            label, latency = llm_manager.generate_label(m_type, m_name, item['content'])
            evaluator.log_result(
                m_name, "labeling", item['content'][:50], item['ground_truth'], label, latency, evaluator.get_memory_usage()
            )
            
    summary_df = evaluator.get_summary_metrics()
    
    # Generate graphs
    vis_engine.plot_accuracy_comparison(summary_df, "static/accuracy.png")
    vis_engine.plot_latency_comparison(summary_df, "static/latency.png")
    vis_engine.plot_similarity_comparison(summary_df, "static/similarity.png")
    vis_engine.plot_memory_usage(summary_df, "static/memory.png")
    
    return summary_df.to_dict(orient="records")

@app.get("/api/metrics")
async def get_metrics():
    summary_df = evaluator.get_summary_metrics()
    if summary_df is not None:
        return summary_df.to_dict(orient="records")
    return []

@app.post("/api/search")
async def semantic_search(query: str):
    # Simulated search logic
    explanation, _ = llm_manager.natural_language_query(
        "ollama", "llama3", query, "Simulated context for the search results."
    )
    return {
        "results": [
            {"filename": "file_1_ABC_News.txt", "score": 0.92},
            {"filename": "file_8_Wikipedia.txt", "score": 0.85}
        ],
        "explanation": explanation
    }

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)
