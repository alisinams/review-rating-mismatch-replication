import os, sys
from huggingface_hub import snapshot_download
MODELS = [
 ("cardiffnlp/twitter-roberta-base-sentiment-latest", None),
 ("siebert/sentiment-roberta-large-english", None),
 ("distilbert/distilbert-base-uncased-finetuned-sst-2-english", None),
 ("nlptown/bert-base-multilingual-uncased-sentiment", None),
 ("j-hartmann/sentiment-roberta-large-english-3-classes", None),
 ("sentence-transformers/all-mpnet-base-v2", None),
 ("sentence-transformers/all-MiniLM-L6-v2", None),
 ("intfloat/e5-large-v2", None),
 ("BAAI/bge-large-en-v1.5", None),
 ("microsoft/deberta-v3-base", None),
 ("Qwen/Qwen3-8B", None),
 ("mistralai/Mistral-7B-Instruct-v0.3", ["*.safetensors","*.json","*.model","*.txt"]),
 ("allenai/OLMo-2-1124-7B-Instruct", None),
 ("microsoft/Phi-4-mini-instruct", None),
]
for m, allow in MODELS:
    try:
        p = snapshot_download(m, allow_patterns=allow, ignore_patterns=["*.pth","*.bin","*consolidated*","*.gguf","*.pt","*onnx*","*openvino*"])
        print("OK", m, flush=True)
    except Exception as e:
        print("FAIL", m, type(e).__name__, str(e)[:200], flush=True)
