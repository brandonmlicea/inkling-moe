import json, sys, urllib.request
sys.stdout.reconfigure(encoding="utf-8")
port, prompt, n = sys.argv[1], sys.argv[2], int(sys.argv[3]) if len(sys.argv) > 3 else 200
body = {"messages": [{"role": "user", "content": prompt}], "max_tokens": n, "temperature": 0.1, "top_k": 50, "repeat_penalty": 1.1, "chat_template_kwargs": {"enable_thinking": False}, "reasoning_effort": "low"}
req = urllib.request.Request(f"http://127.0.0.1:{port}/v1/chat/completions", json.dumps(body).encode(), {"content-type": "application/json"})
d = json.load(urllib.request.urlopen(req, timeout=1800))
t = d.get("timings", {}); m = d["choices"][0]["message"]
print(f"gen {t.get('predicted_per_second', 0):.1f} tok/s ({t.get('predicted_n')} tok), prompt {t.get('prompt_per_second', 0):.1f} tok/s | " + ((m.get("content") or "") + " [think:" + str(len(m.get("reasoning_content") or "")) + "]").replace("\n", " ")[:260])
