"""Minimal OpenAI-compatible chat server over torchnative generate, for bench_api.py.

One request at a time, greedy decoding, SSE streaming, a final usage chunk. It serves a Hugging Face
causal LM through `from_pretrained` / `generate`, so with the torchnative shim on PYTHONPATH the
tokens come from torchnative, and with upstream torch they come from upstream (bench_api.py labels
which one it got from the `/health` route, which reports where `torch` was imported from).

Run: python api_server_torchnative.py --model Qwen/Qwen3.5-0.8B --port 8191 [--device cpu|mps]
"""

import argparse
import json
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer


class _TokenStream:
    """A generate() streamer that hands every new token id to a callback."""

    def __init__(self, on_token):
        self.on_token = on_token
        self._skipped_prompt = False

    def put(self, value):
        if not self._skipped_prompt:
            self._skipped_prompt = True
            return
        for t in value.reshape(-1).tolist():
            self.on_token(int(t))

    def end(self):
        pass


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--port", type=int, default=8191)
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--dtype", default="float32")
    args = ap.parse_args()

    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    tok = AutoTokenizer.from_pretrained(args.model)
    model = AutoModelForCausalLM.from_pretrained(args.model, torch_dtype=getattr(torch, args.dtype))
    model = model.to(args.device).eval()
    lock = threading.Lock()

    class Handler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def log_message(self, *a):
            pass

        def _json(self, obj, code=200):
            body = json.dumps(obj).encode()
            self.send_response(code)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self):
            if self.path.endswith("/health"):
                self._json({"status": "ok", "torch_file": getattr(torch, "__file__", ""), "model": args.model,
                            "device": args.device, "dtype": args.dtype, "drafting": "none"})
            elif self.path.endswith("/models"):
                self._json({"object": "list", "data": [{"id": args.model, "object": "model"}]})
            else:
                self._json({"error": "not found"}, 404)

        def do_POST(self):
            if not self.path.endswith("/chat/completions"):
                return self._json({"error": "not found"}, 404)
            req = json.loads(self.rfile.read(int(self.headers.get("Content-Length", "0"))))
            max_tokens = int(req.get("max_tokens", 64))
            msgs = req["messages"]
            try:
                text = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True,
                                               **(req.get("chat_template_kwargs") or {}))
            except TypeError:
                text = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
            ids = tok(text, return_tensors="pt", add_special_tokens=False).input_ids.to(args.device)
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream")
            self.send_header("Transfer-Encoding", "chunked")
            self.end_headers()

            def send(obj):
                data = b"data: " + (json.dumps(obj) if obj != "[DONE]" else "[DONE]").encode() + b"\n\n"
                self.wfile.write(b"%x\r\n" % len(data) + data + b"\r\n")
                self.wfile.flush()

            gen, sent = [], [""]

            def on_token(t):
                gen.append(t)
                full = tok.decode(gen, skip_special_tokens=True)
                if full.endswith("�"):
                    return
                delta = full[len(sent[0]):]
                sent[0] = full
                if delta:
                    send({"object": "chat.completion.chunk", "model": args.model,
                          "choices": [{"index": 0, "delta": {"content": delta}, "finish_reason": None}]})

            with lock:
                with torch.no_grad():
                    model.generate(ids, max_new_tokens=max_tokens, do_sample=False,
                                   streamer=_TokenStream(on_token), pad_token_id=tok.pad_token_id or 0)
            send({"object": "chat.completion.chunk", "model": args.model,
                  "choices": [{"index": 0, "delta": {}, "finish_reason": "stop"}],
                  "usage": {"prompt_tokens": int(ids.shape[1]), "completion_tokens": len(gen),
                            "total_tokens": int(ids.shape[1]) + len(gen)}})
            send("[DONE]")
            self.wfile.write(b"0\r\n\r\n")
            self.wfile.flush()

    ThreadingHTTPServer(("127.0.0.1", args.port), Handler).serve_forever()


if __name__ == "__main__":
    main()
