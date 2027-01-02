"""Adapter for the shared PenLogic workspace (branch `workspace`, ws/workers.py protocol).

The workspace runs each solver as a long-lived worker: the worker prints one JSON "ready" line, then
answers one JSON request per line. This file is that worker for open question answering.

How the workspace owner wires it in (their files, their call; nothing here edits them):

    # ws/worker_qa.py  (three lines)
    import runpy, sys
    sys.path.insert(0, "/home/trevor/Projects/Research/nonneural-qa")
    runpy.run_module("nnqa.workspace_adapter", run_name="__main__")

    # then, anywhere in the workspace:
    from ws import workers
    r = workers.get("qa").call("answer", timeout=120, question="Who wrote Pride and Prejudice?")
    # r = {"answer": "...", "refused": false, "confidence": 0.93, "citations": ["Wikipedia: ... (passage N)"],
    #      "route": "factoid", "qclass": "factoid", "atype": "PERSON"}

Methods
    answer(question)                      -> the full answer dict (always check "refused")
    choice(question, options)             -> pick among options [[label, text], ...]; refuses if unclear
    passages(query, k=5)                  -> raw BM25 passages [{"title","pid","text"}] for other modules
    lead(title)                           -> first sentences of the Wikipedia article with that title, or null

Contract: every non-refused answer carries at least one citation ("Wikipedia: Title (passage N)",
"local docs: name(1) (passage N)", or "computation"). A caller must not present an answer without its
citation, and must treat refused=true as "I don't know".
The first call takes up to a minute while the index pages in; later calls take 0.2–10 s.
Pin a tag (qa-freeze-2.1 or later). The index server binary for protocol 2 is kept with the index at
/srv/ai/projects/nonneural-qa-index/bin/qaidx-p2, so a `git archive` export of a tag works without a
Rust build. If no server speaking the client's protocol is found, the ready line says
{"ready": false, "error": ...} and the worker exits, instead of answering with bad JSON.
"""
import json, sys, os

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


def main():
    from nnqa import api, search
    from nnqa.analyze import classify
    try:
        import subprocess
        commit = subprocess.run(["git", "-C", os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "describe", "--tags", "--always"],
                                capture_output=True, text=True).stdout.strip() or "export"
    except Exception:
        commit = ""
    try:
        W = search.wiki()  # fail here, clearly, if no server speaking our protocol is available
        ready = {"ready": True, "api": "nnqa-1", "commit": commit, "proto": search.PROTO, "server": W.bin}
    except Exception as e:
        ready = {"ready": False, "api": "nnqa-1", "commit": commit, "proto": search.PROTO, "error": f"{type(e).__name__}: {e}"[:400]}
    print(json.dumps(ready), flush=True)
    if not ready["ready"]:
        return
    for line in sys.stdin:
        try:
            req = json.loads(line)
            m = req.pop("method")
            if m == "answer":
                out = api.answer(req["question"])
            elif m == "choice":
                out = api.choice(classify(req["question"]), [tuple(o) for o in req["options"]])
            elif m == "passages":
                hits = search.wiki().search(req["query"], k=int(req.get("k", 5)))
                out = {"passages": [{"title": h["t"], "pid": h["pid"], "text": h["x"]} for h in hits]}
            elif m == "lead":
                art = api.find_article(req["title"])
                if art:
                    h, ss = api.lead_sentences(art["aid"], 3)
                    out = {"title": h["t"], "pid": h["pid"], "sentences": ss}
                else:
                    out = {"title": None}
            else:
                out = {"error": f"unknown method {m}"}
        except (Exception, MemoryError) as e:
            out = {"error": f"{type(e).__name__}: {e}"[:300]}
        print(json.dumps(out), flush=True)


if __name__ == "__main__":
    main()
