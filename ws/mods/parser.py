"""The merged value-search parser (learn-freeze-7: flow.py + spot.py) as one workspace operation.

The workspace's primary grammar stays the freeze-4 grammar (ws/legacy/flow_v4.py): its noun phrases call
back into the workspace, which is how the board, chart and modules compose. The new parser reads a whole
clause its own way (finds skill values anywhere in the clause and combines them by typed search), so it
is a clause-level candidate the router tries after the grammar and the typed operations. It shares the
workspace's history, so "it" and "that number" mean the same thing to both.
"""
import re
from flow import Fail
from ws.core import op


def _parser(ws):
    p = ws.cache.get("spot_flow")
    if p is None:
        import flow as new_flow
        import chat
        p = new_flow.Flow(ws.state, [], None, ws.list_demos, ws.flow.text)
        ws.cache["spot_flow"] = p
    p.hist = ws.flow.hist                      # one history for both readers
    return p


@op("parser.spot", ins=("text",), out="any", cues="")
def spot_clause(ws, phrase):
    from ws.settings import on
    if not on("spot") or getattr(ws, "_in_spot", False) or not ws.decisions or ws.decisions[-1][0] != "clause":
        return None
    ws._in_spot = True
    try:
        v, is_out, verdict = _parser(ws).clause(phrase)
    finally:
        ws._in_spot = False
    if verdict == "__skip__" or (v is None and verdict is None):
        return None
    ws.stats["spot"] = ws.stats.get("spot", 0) + 1
    return verdict if verdict else v              # a yes/no verdict is returned as its sentence
