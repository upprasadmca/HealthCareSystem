from langchain_community.document_loaders import CSVLoader
from langchain_community.embeddings import HuggingFaceEmbeddings 
from langchain_classic.text_splitter import RecursiveCharacterTextSplitter
from langchain_community.vectorstores import Chroma

def load_data(file_path: str) -> list:
    """
    Load healthcare data from a CSV file.

    Args:
        file_path (str): The path to the CSV file.
    Returns:
        List[Document]: A list of documents loaded from the CSV file.
   """        
    loader = CSVLoader(file_path=file_path)
    documents = loader.load()
    print("Displaying sample document content:")
    print(len(documents))  # Print number of documents loaded
    #text_splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=100)
    #documents = text_splitter.split_documents(documents)
    return documents

def get_embedding_model(model_name: str = "sentence-transformers/all-MiniLM-L6-v2"):
    """
    Initialize and return the embedding model.

    Args:
        model_name (str): The name of the embedding model to use.
    Returns:
        HuggingFaceEmbeddings: The initialized embedding model. 
    """
    embedding_model = HuggingFaceEmbeddings(model_name=model_name)
    return embedding_model

def create_vector_store(documents: list, embedding_model, persist_directory: str):  
    """
    Create and return a Chroma vector store from documents.

    Args:
        documents (List[Document]): The list of documents to index.
        embedding_model: The embedding model to use.
        persist_directory (str): Directory to persist the vector store.
    Returns:
        Chroma: The created Chroma vector store.
    """      
    vector_store = Chroma.from_documents(
        documents=documents,
        embedding=embedding_model,
        persist_directory=persist_directory
    )
    return vector_store

def build_vector_store(file_path: str, model_name: str='sentence-transformers/all-MiniLM-L6-v2', persist_directory: str='vector_store/healthcare_data', doc_size:int=500) -> Chroma:    
    """
    Build and return a Chroma vector store from a CSV file.

    Args:
        file_path (str): The path to the CSV file.
        model_name (str): The name of the embedding model to use.
        persist_directory (str): Directory to persist the vector store. 
    Returns:
        Chroma: The created Chroma vector store.
    """
    documents = load_data(file_path)
    embedding_model = get_embedding_model(model_name)
    vector_store = create_vector_store(documents[:doc_size], embedding_model, persist_directory)
    return vector_store

def save_vector_store(vector_store: Chroma):
    """
    Persist the Chroma vector store to disk.

    Args:
        vector_store (Chroma): The Chroma vector store to persist.
    """    
    vector_store.persist()
    print("Vector store persisted successfully.")

def load_vector_store(persist_directory: str, model_name: str) -> Chroma:
    """
    Load and return a Chroma vector store from disk.

    Args:
        persist_directory (str): Directory where the vector store is persisted.
        model_name (str): The name of the embedding model to use.
    Returns:
        Chroma: The loaded Chroma vector store.
    """    
    vector_store = Chroma(
        persist_directory=persist_directory,
        embedding_function=get_embedding_model(model_name)
    )
    return vector_store

     