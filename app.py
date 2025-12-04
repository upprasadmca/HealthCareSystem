import logging
import gradio as gr
import rag as rag
from util import MODEL_NAME, ENCODE_MODEL_NAME, PERSIST_DIR 
healthcare_rag = rag.HealthCareRag(None, MODEL_NAME, 
              rag.prompt_template, PERSIST_DIR, 
              ENCODE_MODEL_NAME
           )
    
def chatbot_response(message, chat_history):
    # Placeholder for chatbot logic
    logging.info(f"message:{message}")
    response = healthcare_rag.answer_query(message)
    chat_history = chat_history or []
    chat_history.append({"role": "user", "content": message})
    chat_history.append({"role": "assistant", "content": response})
    return chat_history, chat_history

with gr.Blocks() as app:
    gr.Markdown("# Health Care Assistance Tool")
    gr.Markdown("Helping to Health team to provide answers for healthcare-related queries")
    chatbot = gr.Chatbot(type="messages")
    state = gr.State([])
    msg = gr.Textbox(label="Message")
    msg.submit(chatbot_response, [msg, state], [chatbot, state])

if __name__ == "__main__":
    app.launch(share=False, debug=True)