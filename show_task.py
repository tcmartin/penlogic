import json,sys
from pathlib import Path
D={'arc1':'/home/trevor/Projects/Research/penlogic/arc-data/data/training','arc2':'/home/trevor/Projects/Research/penlogic/arc2-data/data/training'}
def fmt(g): return '\n'.join(''.join('.' if v==0 else str(v) for v in r) for r in g)
for tid in sys.argv[1:]:
    s,t=tid.split(':') if ':' in tid else ('arc1',tid)
    if s=='arc2new': s='arc2'
    d=json.load(open(f"{D[s]}/{t}.json"))
    print('=====',tid)
    for e in d['train']+d['test']:
        a,b=e['input'],e.get('output')
        A=fmt(a).split('\n'); B=fmt(b).split('\n') if b else []
        n=max(len(A),len(B)); w=len(A[0])
        print(f"-- {len(a)}x{len(a[0])} -> {len(b) if b else '?'}x{len(b[0]) if b else '?'}")
        for i in range(n):
            print((A[i] if i<len(A) else ' '*w)+'   '+(B[i] if i<len(B) else ''))
