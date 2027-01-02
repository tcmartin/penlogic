"""Cross-pollination through chat: a step learned from list requests answers grid, number and word requests.

    python3 -S tools/demo_transfer.py [STATE_DIR]

Runs a fresh learner (its own state folder), talks to it only through chat.respond, and writes the transcript to
STATE_DIR/transcript.md:
  1. three list requests whose rule ("outside-in order": first, last, second, second-to-last, ...) the search
     can't find; they are answered or refused and stored as episodes;
  2. the same rule on a number's digits, a word's letters and a grid's rows: asked before any sleep;
  3. /sleep: the learner consolidates (synthesis over refused episodes, lifting across kinds, replay gate);
  4. the step-2 requests again, plus fresh ones of each kind.
Caveat (recorded in CORE.md): the synthesis grammar in parts/continual was written with outside-in orders in it.
"""
import json, os, sys, time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
STATE = sys.argv[1] if len(sys.argv) > 1 else "/tmp/penlogic-demo-transfer"
os.environ["PENLOGIC_STATE"] = STATE
os.environ.setdefault("CONTINUAL_BUDGET", "40")
sys.path.insert(0, ROOT)
os.chdir(ROOT)
import chat  # noqa: E402


def oi(s):
    s = list(s)
    out, i, j = [], 0, len(s) - 1
    while i <= j:
        out.append(s[i])
        if i != j:
            out.append(s[j])
        i, j = i + 1, j - 1
    return out


def lst(xs):
    return "[" + ", ".join(map(str, xs)) + "]"


def list_req(rows, q):
    return ", ".join(f"{lst(r)} -> {lst(oi(r))}" for r in rows) + f". What does {lst(q)} become?"


def digits_req(nums, q):
    return ", ".join(f"{n} -> {''.join(oi(str(n)))}" for n in nums) + f", {q} -> ?"


def word_req(ws, q):
    return ", ".join(f"{w} -> {''.join(oi(w))}" for w in ws) + f", {q} -> ?"


def grid_rows(g):
    return [oi(r) for r in g]


def grid_text(g):
    return "\n".join(" ".join(map(str, r)) for r in g)


def grid_req(demos, test):
    parts = ["Each input grid turns into an output grid by the same rule."]
    for k, g in enumerate(demos, 1):
        parts += [f"Example {k} input:", grid_text(g), f"Example {k} output:", grid_text(grid_rows(g))]
    parts += ["Test input:", grid_text(test), "What is the output grid?"]
    return "\n".join(parts)


LISTS = [
    ([[3, 8, 1, 6, 4], [9, 2, 7, 5], [10, 20, 30, 40, 50, 60]], [4, 11, 7, 2, 9, 13]),
    ([[5, 1, 9, 3], [12, 4, 8, 6, 2], [7, 14, 21, 28, 35]], [6, 3, 15, 1, 8]),
    ([[2, 9, 4, 1, 7, 3], [8, 6, 5], [1, 2, 3, 4, 5, 6, 7]], [13, 5, 2, 11]),
]
PROBES = {
    "digits": (digits_req([12345, 908172, 4567], 314159), "".join(oi("314159"))),
    "letters": (word_req(["garden", "planet", "stone"], "window"), "".join(oi("window"))),
    "grid rows": (grid_req([[[1, 2, 3, 4], [5, 6, 7, 8]], [[3, 0, 5, 1, 2], [4, 4, 6, 0, 9], [7, 1, 1, 2, 8]]],
                           [[9, 8, 7, 6, 5], [1, 0, 2, 0, 3]]),
                  grid_text(grid_rows([[9, 8, 7, 6, 5], [1, 0, 2, 0, 3]]))),
}
FRESH = {
    "digits (fresh)": (digits_req([2468, 97531, 102938], 555123), "".join(oi("555123"))),
    "letters (fresh)": (word_req(["bottle", "cactus", "ribbon"], "harbour"), "".join(oi("harbour"))),
    "grid rows (fresh)": (grid_req([[[6, 1, 2], [0, 7, 3]], [[5, 5, 0, 1], [2, 3, 4, 8], [9, 0, 0, 6]]],
                                   [[1, 2, 3, 4, 5, 6], [7, 8, 9, 0, 1, 2]]),
                          grid_text(grid_rows([[1, 2, 3, 4, 5, 6], [7, 8, 9, 0, 1, 2]]))),
    "list (fresh)": (list_req([[4, 5, 6, 7], [1, 3, 5, 7, 9]], [20, 30, 40, 50, 60, 70, 80]), lst(oi([20, 30, 40, 50, 60, 70, 80]))),
}

out = [f"# Cross-pollination through chat ({time.strftime('%Y-%m-%d %H:%M')})", "", f"State: {STATE}", ""]


def ask(label, text, expect=None):
    t0 = time.time()
    reply, _ = chat.respond([{"role": "user", "content": text}])
    ok = None if expect is None else (expect.replace(" ", "").replace("\n", "") in reply.replace(" ", "").replace("\n", ""))
    route = chat._ROUTE.get("route")
    prog = (chat._ROUTE.get("evidence") or {}).get("program")
    verdict = {True: "RIGHT", False: "WRONG" if not reply.startswith("I can't") else "refused", None: ""}[ok]
    out.append(f"**{label}** ({time.time() - t0:.0f} s, {route}, program {prog}): {verdict}")
    out.append("```\n" + text + "\n---\n" + reply + "\n```")
    print(label, verdict, route, prog, flush=True)
    return ok


out.append("## 1. Lists (the rule is taught only here)")
for rows, q in LISTS:
    ask("list", list_req(rows, q), lst(oi(q)))
out.append("## 2. Other kinds, before sleep")
before = {k: ask(k, t, e) for k, (t, e) in PROBES.items()}
out.append("## 3. Sleep")
t0 = time.time()
reply, _ = chat.respond([{"role": "user", "content": "/sleep"}])
out.append(f"/sleep ({time.time() - t0:.0f} s): {reply}")
print("sleep:", reply, flush=True)
reply, _ = chat.respond([{"role": "user", "content": "/library"}])
out.append(f"/library: {reply}")
out.append("## 4. After sleep")
after = {k: ask(k, t, e) for k, (t, e) in PROBES.items()}
fresh = {k: ask(k, t, e) for k, (t, e) in FRESH.items()}
out.append("## Summary")
out.append("| request | before sleep | after sleep |")
out.append("|---|---|---|")
for k in PROBES:
    out.append(f"| {k} | {before[k]} | {after[k]} |")
for k in FRESH:
    out.append(f"| {k} | (not asked) | {fresh[k]} |")
open(os.path.join(STATE, "transcript.md"), "w").write("\n".join(out) + "\n")
print(json.dumps({"before": before, "after": after, "fresh": fresh}))
