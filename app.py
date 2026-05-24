import streamlit as st
import pandas as pd
import os
from llm_manager import LLMManager
from data_factory import DataFactory
from evaluator import Evaluator
from vis_engine import VisEngine
import time
import PyPDF2
import docx
import io

st.set_page_config(page_title="LSFS - LLM Semantic File System", layout="wide")

def extract_text(file):
    name = file.name.lower()
    content = ""
    try:
        if name.endswith(".txt"):
            content = file.read().decode("utf-8", errors="ignore")
        elif name.endswith(".pdf"):
            pdf_reader = PyPDF2.PdfReader(file)
            for page in pdf_reader.pages:
                text = page.extract_text()
                if text:
                    content += text + "\n"
        elif name.endswith(".docx"):
            doc = docx.Document(file)
            for para in doc.paragraphs:
                content += para.text + "\n"
    except Exception as e:
        st.error(f"Error reading {name}: {str(e)}")
    return content

# Initialize components
if 'llm_manager' not in st.session_state:
    st.session_state.llm_manager = LLMManager()
if 'data_factory' not in st.session_state:
    st.session_state.data_factory = DataFactory()
if 'evaluator' not in st.session_state:
    st.session_state.evaluator = Evaluator()
if 'vis_engine' not in st.session_state:
    st.session_state.vis_engine = VisEngine()
if 'df_results' not in st.session_state:
    st.session_state.df_results = pd.DataFrame()

# Sidebar
st.sidebar.title("LSFS Control Panel")
app_mode = st.sidebar.selectbox("Select Mode", ["Semantic Indexing", "LLM Performance Comparison", "Natural Language Search"])

st.title("LSFS – LLM-Based Semantic File System")
st.markdown("---")

if app_mode == "Semantic Indexing":
    st.header("Upload and Index Files")
    col1, col2 = st.columns([1, 2])
    
    with col1:
        uploaded_files = st.file_uploader("Choose files", accept_multiple_files=True)
        model_type = st.radio("Model Backend", ["ollama", "huggingface"])
        if model_type == "ollama":
            model_name = st.selectbox("Select Model", st.session_state.llm_manager.ollama_models)
        else:
            model_name = st.selectbox("Select Model", list(st.session_state.llm_manager.hf_models.keys()))
        
        if st.button("Run Semantic Indexing"):
            if uploaded_files:
                with st.spinner(f"Indexing with {model_name}..."):
                    progress_bar = st.progress(0)
                    for i, file in enumerate(uploaded_files):
                        content = extract_text(file)
                        if not content.strip():
                            st.warning(f"Could not extract text from {file.name}")
                            continue
                            
                        # Generate label
                        label, latency = st.session_state.llm_manager.generate_label(model_type, model_name, content)
                        # Generate summary
                        summary, _ = st.session_state.llm_manager.summarize_document(model_type, model_name, content)
                        
                        st.session_state.evaluator.log_result(
                            model_name, "labeling", content[:100], "Simulated GT", label, latency, st.session_state.evaluator.get_memory_usage()
                        )
                        
                        st.success(f"File: {file.name} | Label: {label}")
                        st.info(f"Summary: {summary}")
                        progress_bar.progress((i + 1) / len(uploaded_files))
            else:
                st.warning("Please upload files first.")

elif app_mode == "LLM Performance Comparison":
    st.header("LLM Evaluation Pipeline")
    
    if st.button("Run Comparison on Research Datasets"):
        with st.spinner("Executing comparison suite... This may take a while."):
            datasets = st.session_state.data_factory.generate_all_datasets(n_per_dataset=5)
            models = [
                ("ollama", "llama3"), ("ollama", "phi3"),
                ("huggingface", "flan-t5"), ("huggingface", "bart-summarizer")
            ]
            
            total_tasks = len(datasets) * len(models)
            p_bar = st.progress(0)
            count = 0
            
            for m_type, m_name in models:
                for item in datasets:
                    label, latency = st.session_state.llm_manager.generate_label(m_type, m_name, item['content'])
                    st.session_state.evaluator.log_result(
                        m_name, "labeling", item['content'][:50], item['ground_truth'], label, latency, st.session_state.evaluator.get_memory_usage()
                    )
                    count += 1
                    p_bar.progress(count / total_tasks)
            
            st.session_state.df_results = st.session_state.evaluator.get_summary_metrics()
            st.success("Comparison Complete!")

    if not st.session_state.df_results.empty:
        st.subheader("Model Comparison Metrics")
        st.dataframe(st.session_state.df_results.style.highlight_max(axis=0))
        
        col1, col2 = st.columns(2)
        with col1:
            st.session_state.vis_engine.plot_accuracy_comparison(st.session_state.df_results, "accuracy.png")
            st.image("accuracy.png")
            st.session_state.vis_engine.plot_latency_comparison(st.session_state.df_results, "latency.png")
            st.image("latency.png")
        with col2:
            st.session_state.vis_engine.plot_similarity_comparison(st.session_state.df_results, "similarity.png")
            st.image("similarity.png")
            st.session_state.vis_engine.plot_memory_usage(st.session_state.df_results, "memory.png")
            st.image("memory.png")

elif app_mode == "Natural Language Search":
    st.header("Semantic Prompt Search")
    query = st.text_input("Enter your natural language query (e.g., 'Find documents about finance and markets')")
    
    if query:
        st.info(f"Searching for: {query}")
        # In a real system, we'd use the vector DB here. For the demo, we show the prompt-based retrieval.
        st.markdown("### Search Results")
        # Simulated retrieval
        st.write("1. file_4_ABC_News.txt | Score: 0.92")
        st.write("2. file_12_Wikipedia.txt | Score: 0.85")
        
        if st.checkbox("Ask LLM to explain results"):
            m_type = "ollama"
            m_name = "llama3"
            explanation, _ = st.session_state.llm_manager.natural_language_query(
                m_type, m_name, query, "The document file_4_ABC_News.txt discusses political changes and stock market earnings."
            )
            st.write(f"**LLM Explanation:** {explanation}")
