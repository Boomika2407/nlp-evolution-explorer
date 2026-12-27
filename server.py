# Serves the website and returns real attention weights for three attention types.
import json
from functools import lru_cache, partial
from http.server import ThreadingHTTPServer, SimpleHTTPRequestHandler
from pathlib import Path
import torch
from transformers import AutoTokenizer, AutoModel, AutoModelForSeq2SeqLM

@lru_cache(maxsize=None)  # load each model only once, when first needed
def load(name, cls=AutoModel):
    return AutoTokenizer.from_pretrained(name), cls.from_pretrained(name, attn_implementation="eager").eval()

@torch.no_grad()
def attend(text, kind, head):
    if kind == "cross":  # decoder looks at encoder output (T5)
        tok, model = load("t5-small", AutoModelForSeq2SeqLM)
        x = tok("translate English to French: " + text, return_tensors="pt", truncation=True, max_length=40)
        y = model.generate(**x, max_new_tokens=30)
        out = model(**x, decoder_input_ids=y, output_attentions=True)
        att, rows, cols = out.cross_attentions[-1][0], y[0], x["input_ids"][0]
    else:  # self = DistilBERT (sees all), masked = DistilGPT-2 (sees earlier only)
        tok, model = load("distilgpt2" if kind == "masked" else "distilbert-base-uncased")
        x = tok(text, return_tensors="pt", truncation=True, max_length=30)
        att = model(**x, output_attentions=True).attentions[-1][0]
        rows = cols = x["input_ids"][0]
    heads = att.shape[0]
    att = att.mean(0) if head == 0 else att[min(head, heads) - 1]  # 0 = average
    words = lambda ids: [tok.decode([int(i)]) for i in ids]
    return {"rows": words(rows), "cols": words(cols), "attention": att.tolist(), "heads": heads}

class Handler(SimpleHTTPRequestHandler):
    def do_POST(self):
        if self.path != "/attention":
            return self.send_error(404)
        body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        try:
            code, result = 200, attend(body["text"], body["type"], int(body["head"]))
        except Exception as e:
            code, result = 500, {"error": str(e)}
        self.send_response(code)
        self.send_header("Content-Type", "application/json")
        self.end_headers()
        self.wfile.write(json.dumps(result).encode())

print("Open http://localhost:8000")
ThreadingHTTPServer(("127.0.0.1", 8000), partial(Handler, directory=str(Path(__file__).parent))).serve_forever()
