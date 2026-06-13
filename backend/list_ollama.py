import requests

r = requests.get('http://localhost:11434/api/tags')
models = r.json()['models']
print("Ollama 可用模型:")
for m in models:
    print(f"  {m['name']} - {m['size']/(1024**3):.1f}GB")
