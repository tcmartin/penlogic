"""Print architecture metadata and save the chat template from each GGUF file."""
import sys, json
from pathlib import Path
import gguf
for p in map(Path, sys.argv[1:]):
    r = gguf.GGUFReader(p)
    meta = {}
    for k, f in r.fields.items():
        if k.startswith(("tokenizer.ggml.tokens", "tokenizer.ggml.merges", "tokenizer.ggml.token_type", "tokenizer.ggml.scores")):
            continue
        try: v = f.contents()
        except Exception: continue
        meta[k] = v
    name = p.name.split("-UD")[0].split(".gguf")[0]
    Path(name + ".template.jinja").write_text(str(meta.get("tokenizer.chat_template", "")))
    small = {k: v for k, v in meta.items() if k != "tokenizer.chat_template" and len(str(v)) < 300}
    Path(name + ".meta.json").write_text(json.dumps(small, indent=1, default=str))
    emb = next(t for t in r.tensors if t.name == "token_embd.weight")
    out = [t for t in r.tensors if t.name == "output.weight"]
    print(name, "tensors", len(r.tensors), "embd", emb.tensor_type.name, list(emb.shape), "output", out[0].tensor_type.name if out else "tied")
    for k in sorted(small):
        if any(s in k for s in ("block_count", "embedding_length", "head_count", "expert", "context_length", "architecture", "rope", "full_attention", "ssm", "linear")):
            print("  ", k, small[k])
