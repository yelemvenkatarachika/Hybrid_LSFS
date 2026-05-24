class LLMRouter:
    def __init__(self):
        # Mapping task types to preferred model backends
        self.routing_table = {
            "labeling": ("ollama", "phi3"), # Small, fast for short labels
            "summarization": ("huggingface", "bart-summarizer"), # Specialized in CNN/Daily Mail summarization
            "search": ("ollama", "llama3"), # High accuracy for understanding complex queries
            "complex_reasoning": ("ollama", "mistral")
        }

    def get_best_model(self, task_type):
        """
        Returns the optimal (model_type, model_name) for a given task.
        """
        return self.routing_table.get(task_type, ("ollama", "llama3"))

    def route_task(self, manager, task_type, text_content, query=None):
        m_type, m_name = self.get_best_model(task_type)
        
        if task_type == "labeling":
            return manager.generate_label(m_type, m_name, text_content)
        elif task_type == "summarization":
            return manager.summarize_document(m_type, m_name, text_content)
        elif task_type == "search" and query:
            return manager.natural_language_query(m_type, m_name, query, text_content)
        else:
            return "Invalid task or missing query", 0

if __name__ == "__main__":
    router = LLMRouter()
    print(f"Best model for labeling: {router.get_best_model('labeling')}")
    print(f"Best model for summarization: {router.get_best_model('summarization')}")
