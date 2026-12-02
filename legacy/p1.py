# LEGACY: first smoke test of Ollama. Uses llama3.1:8b; the README results use qwen3:4b.
import ollama
r = ollama.chat(model="llama3.1:8b", messages=[{"role": "user", "content": "Say hi"}])
print(r["message"]["content"])

