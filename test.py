
import rag as rag
from util import MODEL_NAME, ENCODE_MODEL_NAME, PERSIST_DIR 

def TestRag():
    query = "list the patients who have been diagnosed with diabetes in the last year."
    rag_obj = rag.HealthCareRag(None, MODEL_NAME, 
              rag.prompt_template, PERSIST_DIR, 
              ENCODE_MODEL_NAME
              )
    answer = rag_obj.answer_query(query, k=5)
    print("Answer:", answer)    