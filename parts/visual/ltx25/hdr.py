import json, struct, sys, collections
def header(p):
    with open(p,'rb') as f:
        n=struct.unpack('<Q',f.read(8))[0]; return json.loads(f.read(n))
if __name__=="__main__":
    h=header(sys.argv[1]); meta=h.pop('__metadata__',None)
    if meta:
        for k,v in meta.items(): print('META',k,str(v)[:3000])
    print(len(h),'tensors')
    if len(sys.argv)>2 and sys.argv[2]=='all':
        for k in sorted(h): print(k,h[k]['dtype'],h[k]['shape'])
