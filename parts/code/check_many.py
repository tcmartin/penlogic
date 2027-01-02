"""Run inside the sandbox: read {"cands": [...], "tests": str} as JSON on
stdin, exec each candidate in a fresh namespace followed by the tests, print
a JSON list of booleans."""
import json
import os
import signal
import sys


class TO(BaseException):
    pass


def alarm(*a):
    raise TO


def main():
    job = json.loads(sys.stdin.read())
    res = []
    # candidates may print: keep their output away from the result channel (round 6 fix; before it,
    # a candidate printing "1" could be read as a pass)
    real = sys.stdout
    sys.stdout = open(os.devnull, "w")
    real.write("@@START@@")
    signal.signal(signal.SIGPROF, alarm)
    import time
    end = time.process_time() + job.get("total", 1e9)
    for code in job["cands"]:
        if time.process_time() > end:
            res.append(False)
            continue
        ns = {"__name__": "cand"}
        signal.setitimer(signal.ITIMER_PROF, job.get("secs", 2))
        try:
            exec(compile(code + "\n" + job["tests"], "<cand>", "exec"), ns)
            ok = True
        except BaseException:
            ok = False
        finally:
            signal.setitimer(signal.ITIMER_PROF, 0)
        res.append(ok)
        real.write("1" if ok else "0")
        real.flush()
    real.write("\n@@RESULT@@" + json.dumps(res) + "\n")


main()
