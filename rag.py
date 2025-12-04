import os
os.environ["TOKENIZERS_PARALLELISM"] = "true"
os.environ['TF_ENABLE_ONEDNN_OPTS'] = "0"
os.environ["TRANSFORMERS_OFFLINE"] = "1"
import logging
import torch
from data import load_vector_store, get_embedding_model
from sentence_transformers import SentenceTransformer
#from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_huggingface import HuggingFaceEmbeddings  
from langchain_huggingface.llms import HuggingFacePipeline
from transformers import AutoTokenizer, AutoModelForCausalLM, pipeline, BitsAndBytesConfig
from langchain_core.prompts import ChatPromptTemplate, PromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_community.llms import ollama
from util import format_docs, SYSTEM_PROMPT, HUMAN_PROMPT, FEW_SHORTS_MESSAGE_PROMPT
import llm_model as model
import multiprocessing
threads = multiprocessing.cpu_count()
os.environ["OLLAMA_NUM_THREADS"] = str(threads)

prompt_template = ChatPromptTemplate.from_messages([
    ("system", SYSTEM_PROMPT),
    ("human", FEW_SHORTS_MESSAGE_PROMPT),
    ("human", HUMAN_PROMPT),
])

class HealthCareModel:

    def __init__(self, vector_store, model_name, prompt_template):
        logging.info("Initializing HealthCareModel...")
        self.vector_store = vector_store
        self.llm = self.ollama(model_name)
        self.prompt_template = prompt_template
      
    def load_vector_store(self, persist_directory: str, encode_model_name: str):
        """Load the Chroma vector store from disk."""
        self.vector_store = load_vector_store(persist_directory, encode_model_name)
        self.embedding_model = get_embedding_model(encode_model_name)
        self.vector_store_query = self.vector_store.as_retriever(
            search_type="similarity",
            search_kwargs={"k": 10}
        )
    def answer_query(self, query: str, k: int = 2) -> str:
        """Answer a query using retrieval-augmented generation."""
        response_docs = self.vector_store_query.invoke(query)
        logging.info(f"Retrieved {len(response_docs)} documents from vector store.")
        context = format_docs(response_docs)
        out_parser = StrOutputParser()
        result = (self.prompt_template | self.llm | out_parser).invoke({
            "question": query,
            "context": context
        })
        return result
    
    def ollama(self, model_name):
        return model.OllamaServerLLM(model=model_name)

    
class HealthCareRag(HealthCareModel):
      def __init__(self, vector_store, model_name, prompt_template, persist_directory:str, encode_model_name:str):
          super().__init__(None, model_name, prompt_template) 
          self.load_vector_store(persist_directory, encode_model_name)
      def answer_query(self, query: str, k: int = 2) -> str:
          return super().answer_query(query, k)          