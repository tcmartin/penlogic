"""Run inside the sandbox. Reads JSON on stdin:
  {"cands": [code...], "name": f, "inputs": [repr(args)...], "idem": bool,
   "secs": per-call CPU seconds, "total": CPU seconds for the whole job}
For every candidate prints one JSON line: a list with one entry per input,
each entry the repr of the output (or "!EXC:<type>", "!TIME"), followed,
when idem is set, by a second list: repr(f(out)) for each input.
Candidates that fail to load print ["!LOAD"].
"""
import copy
import json
import re
import signal
import sys
import time


class TO(BaseException):
    pass


def alarm(*a):
    raise TO


ADDR = re.compile(r" at 0x[0-9a-f]+")
SAFE = {"__builtins__": {}, "set": set, "frozenset": frozenset, "float": float, "inf": float("inf"),
        "nan": float("nan")}


def rep(v):
    try:
        r = repr(v)
    except BaseException:
        return "!REPR"
    if len(r) > 600:
        r = r[:600] + "..."
    return ADDR.sub("", r)


def main():
    job = json.loads(sys.stdin.read())
    signal.signal(signal.SIGPROF, alarm)
    secs = job.get("secs", 0.25)
    end = time.process_time() + job.get("total", 20)
    inputs = [eval(s, dict(SAFE)) for s in job["inputs"]]
    idem = job.get("idem", False)
    real = sys.stdout
    sys.stdout = open(__import__("os").devnull, "w")  # candidates' own prints must not corrupt the results
    real.write("@@START@@\n")
    sys.setrecursionlimit(3000)
    for code in job["cands"]:
        ns = {"__name__": "cand"}
        try:
            signal.setitimer(signal.ITIMER_PROF, 1.0)
            exec(compile(code, "<cand>", "exec"), ns)
            signal.setitimer(signal.ITIMER_PROF, 0)
            fn = ns[job["name"]]
        except BaseException:
            signal.setitimer(signal.ITIMER_PROF, 0)
            real.write('["!LOAD"]\n')
            real.flush()
            continue
        outs, again = [], []
        for args in inputs:
            if time.process_time() > end:
                outs.append("!TIME")
                again.append("!TIME")
                continue
            try:
                signal.setitimer(signal.ITIMER_PROF, secs)
                out = fn(*copy.deepcopy(args))
                if hasattr(out, "__next__") and not isinstance(out, (str, bytes)):
                    out = ("!ITER", list(__import__("itertools").islice(out, 200)))
                signal.setitimer(signal.ITIMER_PROF, 0)
                outs.append(rep(out))
            except TO:
                signal.setitimer(signal.ITIMER_PROF, 0)
                outs.append("!TIME")
                out = None
            except BaseException as e:
                signal.setitimer(signal.ITIMER_PROF, 0)
                outs.append("!EXC:" + type(e).__name__)
                out = None
            if idem:
                if outs[-1].startswith("!"):
                    again.append("!NA")
                    continue
                try:
                    signal.setitimer(signal.ITIMER_PROF, secs)
                    o2 = fn(copy.deepcopy(out))
                    signal.setitimer(signal.ITIMER_PROF, 0)
                    again.append(rep(o2))
                except BaseException as e:
                    signal.setitimer(signal.ITIMER_PROF, 0)
                    again.append("!EXC")
        real.write(json.dumps([outs, again] if idem else [outs]) + "\n")
        real.flush()


main()
