# Patch note for the workspace owner (branch `workspace`): continual learning in library mode

Nothing here touches your branch. This is what to change on your side if you want the workspace to learn from
its own conversations, and how your golden set and calibration pool stay protected.

## What it does
Every request with examples that the ICL worker answers becomes an episode in an append-only store. Between
sessions, `sleep` consolidates: recurring solved programs become library entries, steps solved in one domain are
lifted to others (a list step onto a string's letters, a number's digits, grid rows), new primitives are
synthesised from requests the search refused (a sequence grammar; a primitive must solve at least two refused
requests with leave-one-out), and in-context ridge fits that recur are pooled into permanent weights. A new
version goes live only if a replay of held-back old requests from every domain, plus every protected item, loses
no right answer and gains no wrong one.

Measured so far (RESULTS.md): blind stream 1 37.5% -> 51.7% with no forgetting; blind stream 2 no change (the
recurring steps were unsolvable for the search; round 2's synthesis targets exactly that); dev 55.8% -> 68.6%.

## The change on your side (three small edits)
1. **Worker.** `ws/worker_icl.py` speaks JSON lines (`solve`, `next`). `continual/worker.py` speaks the same
   protocol plus `episode`, `guard`, `sleep`, `commit`, `version`:
   ```
   python -m continual.worker /path/to/ws-continual-state --mode library      # cwd: nonneural-continual
   ```
   Point the ICL worker command at it (or run both and prefer the continual answer when it is not refused).
   Replies add `"version"`: log it next to each answer so a regression can be traced to a library version.
2. **Episodes from outside ICL.** When a tool result or a confirmed answer settles a request that has examples,
   send `{"method": "episode", "examples": ..., "query": ..., "answer": ...}`. It is stored as a labelled episode
   and as a dev item, so no later consolidation can lose it.
3. **Protection for golden and calibration.** Send every golden case and calibration-pool case that goes through
   the ICL path once as `{"method": "guard", ..., "set": "golden"}` / `"calibration"`. Each set is its own gate
   domain: right answers may not drop and wrong answers may not rise in it. For your full golden.py (which covers
   cases that never reach ICL), use the two-phase sleep:
   ```
   {"method": "sleep", "commit": false}   ->  {"candidate": "v007-s7-a0", ...}
   run golden.py with a second worker started with --readonly --version v007-s7-a0
   if golden passes:   {"method": "commit", "vid": "v007-s7-a0"}
   ```
   Run sleep offline (it takes minutes: 2-40 on this machine at load 30), never inside a conversation.

## Costs and cautions
- The worker loads icl-freeze-5 from nonneural-continual/vendor/icl-freeze-5 (pinned export), not your
  ws/icl-pinned (icl-freeze-1); icl-freeze-5 is slower per request (about 20 s per list task at load 30 against
  2-4 s for freeze-4) because its search uses its whole anytime budget more often. Keep your 45 s limit.
- The answer checker (weights mode) is off in library mode; keep it off (RESULTS.md section 7).
- The store grows by one JSON line per request (a few hundred bytes); versions are small JSON files; the pooled
  ridge statistics are a few MB per version.
