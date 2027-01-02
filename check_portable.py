"""Run the copied bundle with Python site packages disabled and a guard on file opens."""

import json, subprocess, tempfile, sys, shutil
from pathlib import Path


def check(bundle):
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp).resolve()
        shutil.copytree(bundle, root / "bundle")
        wrapper = """
import sys,runpy
from pathlib import Path
root=Path.cwd().resolve()
runtime=Path(sys.base_prefix).resolve()
def guard(event,args):
    if event=='open' and isinstance(args[0],(bytes,str)):
        p=Path(args[0].decode() if isinstance(args[0],bytes) else args[0]).resolve()
        if p.suffix=='.gguf' or (root not in p.parents and runtime not in p.parents):
            raise SystemExit('Outside Python and test directory: '+str(p))
    if event=='socket.connect':raise SystemExit('Network access')
sys.addaudithook(guard)
sys.path.insert(0,str(root/'bundle/src'))
sys.argv=['mini.py','--history','journal']
runpy.run_path('bundle/src/mini.py',run_name='__main__')
"""

        def run(turns):
            return subprocess.check_output(
                [sys.executable, "-IBS", "-c", wrapper],
                cwd=root,
                input="\n".join(turns) + "\n",
                text=True,
                timeout=30,
            ).splitlines()

        out = run(
            [
                "Teach cost: 1 -> 1; 2 -> 4",
                "/probe cost",
                "Teach cost: -1 -> 1",
                "Learn labels: red -> Q; blue -> Q; piano -> L; trumpet -> L",
                "Teach delivery: ship 2 boxes 3 miles -> $17; ship 3 boxes 5 miles -> $25; ship 2 boxes 8 miles -> $32; ship 6 boxes 4 miles -> $28",
            ]
        )
        assert "return for -1?" in out[1], out
        out = run(
            [
                "Apply cost: 7",
                "Classify: green",
                "Ship 5 boxes 20 miles?",
                "Which category best fits a truck: vehicle, fish, or instrument?",
                "What does bank mean in loans savings money?",
                '/pushsim {"cue":"green","state":[-0.5,0.4,0.3,0,1],"goals":{"Q":[0,0,0.785],"L":[0.4,0.1,0]}}',
            ]
        )
        assert (
            out[:3] == ["49", "Q", "$74"]
            and "vehicle" in out[3]
            and "financial" in out[4]
            and json.loads(out[5])["label"] == "Q"
        ), out
        print(
            "isolated restart, numeric probe, labels, sentence, ranking, context and simulation passed"
        )


if __name__ == "__main__":
    check(Path(sys.argv[1]))
