"""Append one qualification record to results/qualify.jsonl."""
import json, os, time
OUT = os.environ.get("QUALIFY_OUT") or os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                                                    "results", "qualify.jsonl")


def record(**kw):
    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    rec = {"t": time.strftime("%Y-%m-%dT%H:%M:%S"), "load1": round(os.getloadavg()[0], 1)}
    rec.update(kw)
    with open(OUT, "a") as f:
        f.write(json.dumps(rec, default=str) + "\n")
    return rec
