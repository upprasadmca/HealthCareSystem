from langchain_classic.llms.base import LLM
from typing import Optional, List
import requests
from pydantic import BaseModel, Field
import json

class OllamaServerLLM(LLM, BaseModel):
    """LangChain LLM wrapper for local Ollama server"""
    model: str = Field(..., description="Model name on Ollama server")
    server_url: str = Field(default="http://127.0.0.1:11434", description="Local Ollama server URL")

    class Config:
        arbitrary_types_allowed = True

    @property
    def _llm_type(self) -> str:
        return "ollama_server"

    def __call__(self, prompt: str, stop: Optional[List[str]] = None) -> str:
        return self._call(prompt, stop)

    def _call(self, prompt: str, stop: Optional[List[str]] = None) -> str:
        final_text = ""
        payload = {"model": self.model, "prompt": prompt}
        response = requests.post(f"{self.server_url}/api/generate", json=payload, stream=True)
        if response.status_code != 200:
            raise Exception(f"Ollama server error: {response.text}")
        for line in response.iter_lines():
            if not line:
                continue
            data = json.loads(line.decode("utf-8"))
            # Append new tokens
            if "response" in data:
                final_text += data["response"]
            # Stop when Ollama sends done=true
            if data.get("done"):
                break

        return final_text

if __name__ == "__main__":
    llm = OllamaServerLLM(model="llama3.2", server_url="http://127.0.0.1:11434")
    prompt = """
    You are a precise assistant.
    Extract only Room Number and Medication for patients admitted urgently.
    Output strictly valid JSON.
    """
    response = llm(prompt)
    print(response)
    print("Ollama Server LLM Response:", response)
