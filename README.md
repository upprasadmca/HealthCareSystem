# Healthcare RAG System

# Healthcare RAG System

A retrieval-augmented generation (RAG) system for medical Q&A powered by hospital patient records.

## Models

### Encoding Model
- **sentence-transformers/all-MiniLM-L6-v2** — Embedding model for document retrieval

### Open Source LLMs (Optional)
- PygmalionAI/pygmalion-2-7b
- mistralai/Mistral-7B-Instruct-v0.3
- microsoft/Phi-3-mini-4k-instruct

### Local Inference (Ollama)
- **llama3.2:latest** (Currently recommended for local deployment)

## System Prompt

```python
("system", (
    "You are a medical assistant using hospital patient records.\n"
    "Answer ONLY using the retrieved context.\n"
    "If the answer is not found, state: 'I cannot find this information in the records.'"
)),
("human", (
    "Question:\n{question}\n\n"
    "Relevant Records:\n{context}\n\n"
    "Provide a clear, concise medical answer."
))
```

## Setup & Installation

### Prerequisites
- Python 3.8+
- Ollama (for local LLM inference)

### Steps

1. **Install Ollama**  
   Download from [ollama.ai](https://ollama.ai)

2. **Download Ollama Model**  
   ```bash
   ollama pull llama3.2:latest
   # OR for alternative models
   ollama pull smurugadass/llm:latest
   ```

3. **Start Ollama Server**  
   ```bash
   ollama serve
   ```
4. **Install dependences**
   ```bash
    pip install -r requirements.txt
   ``` 
5. **Create Vector Database**  
   ```bash
   python setup.py
   ```
   This builds and persists the vector store locally.

6. **Run Application**  
   ```bash
   python app.py
   ```
   Open the interface to start chatting.

## Screenshots

| Screenshot |
|---|
| ![Screenshot 1](images/image.png)   |
| ![Screenshot 2](images/image-1.png) |
| ![Screenshot 3](images/image-2.png) |
| ![Screenshot 4](images/image-3.png) |
| ![Screenshot 5](images/image-4.png)     |