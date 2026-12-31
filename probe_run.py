"""Run inside the sandbox: read {"cands": [code...], "name": f, "probes": [args...]}
as JSON on stdin; print one JSON list of output signatures per candidate."""
import copy
import json
import signal
import sys
import time


class TO(BaseException):
    pass


def alarm(*a):
    raise TO


def main():
    job = json.loads(sys.stdin.read())
    signal.signal(signal.SIGPROF, alarm)
    end = time.process_time() + job.get("total", 5)
    sys.stdout.write("@@START@@\n")
    for code in job["cands"]:
        sig = []
        ns = {"__name__": "cand"}
        try:
            signal.setitimer(signal.ITIMER_PROF, 0.5)
            exec(compile(code, "<cand>", "exec"), ns)
            signal.setitimer(signal.ITIMER_PROF, 0)
            fn = ns[job["name"]]
        except BaseException:
            signal.setitimer(signal.ITIMER_PROF, 0)
            sys.stdout.write(json.dumps(["LOADFAIL"]) + "\n")
            continue
        for args in job["probes"]:
            if time.process_time() > end:
                sig.append("TIME")
                continue
            try:
                signal.setitimer(signal.ITIMER_PROF, 0.2)
                out = fn(*copy.deepcopy(args))
                signal.setitimer(signal.ITIMER_PROF, 0)
                r = repr(out)
                sig.append(r[:200])
            except BaseException as e:
                signal.setitimer(signal.ITIMER_PROF, 0)
                sig.append("EXC")
        sys.stdout.write(json.dumps(sig) + "\n")
        sys.stdout.flush()


main()
