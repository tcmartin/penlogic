"""Command line / pipe interface, for consumers in other Python environments.

  echo "Jo gave Kim 3 apples." | python3 -m nnstruct frames
  python3 -m nnstruct parse < text.txt            # CoNLL-U
  python3 -m nnstruct serve                        # one JSON request per line on stdin:
      {"op": "frames"|"parse"|"main", "text": "..."}  -> one JSON reply per line
"""
import json
import sys


def _clean(fr):
    if fr is None:
        return None
    out = {k: v for k, v in fr.items() if not k.startswith("_")}
    out["relations"] = [{k: (float(v) if k == "value" else v) for k, v in r.items()} for r in fr.get("relations", [])]
    out["roles"] = {r: {k: v for k, v in f.items() if k in ("head", "text", "num", "i", "sent", "wh", "unit", "kind", "per", "proportion", "owner", "each", "type", "asks", "per_value")} for r, f in fr["roles"].items()}
    return out


def handle(op, text):
    from . import frames, parse
    if op == "parse":
        return [[w.as_dict() for w in s] for s in parse(text)]
    if op == "main":
        return _clean(frames(text, main_only=True))
    return [_clean(f) for f in frames(text)]


def main():
    op = sys.argv[1] if len(sys.argv) > 1 else "frames"
    if op == "serve":
        for line in sys.stdin:
            line = line.strip()
            if not line:
                continue
            try:
                req = json.loads(line)
                res = {"ok": True, "result": handle(req.get("op", "frames"), req["text"])}
            except Exception as e:   # keep serving
                res = {"ok": False, "error": "%s: %s" % (type(e).__name__, e)}
            sys.stdout.write(json.dumps(res) + "\n")
            sys.stdout.flush()
        return
    text = sys.stdin.read()
    if op == "parse":
        from .pipeline import parse, to_conllu
        sys.stdout.write(to_conllu(parse(text)))
    else:
        print(json.dumps(handle(op, text), indent=1))


if __name__ == "__main__":
    main()
