import sys, re, collections, numpy as np
from hdr import header
h=header(sys.argv[1]); h.pop('__metadata__',None)
g=collections.OrderedDict(); tot=collections.Counter(); byt=0
for k in sorted(h, key=lambda s:[int(t) if t.isdigit() else t for t in re.split(r'(\d+)',s)]):
    p=re.sub(r'\.\d+\.', '.N.', k); p=re.sub(r'\.\d+\.', '.N.', p)
    v=h[k]; key=(p,v['dtype'],tuple(v['shape']))
    g.setdefault(key,[]).append(k)
    n=int(np.prod(v['shape'])) if v['shape'] else 1; byt+=v['data_offsets'][1]-v['data_offsets'][0]
    tot[v['dtype']]+=n
for (p,d,s),ks in g.items(): print(f"{len(ks):4d} x {p} {d} {list(s)}")
print(tot, byt/1e9,'GB')
