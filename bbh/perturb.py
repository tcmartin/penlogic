"""Meaning-preserving rewrites of sealed questions: shuffled options and renamed people."""
import json,glob,os,re,random,sys
from collections import Counter
from solve import solve
from grade import norm
def same(a,t):
    s=t.strip(); return a.replace(' ','')==s.replace(' ','') if s and set(s)<=set('[](){}<> ') else norm(a)==norm(t)
NAMES='Alice Bob Claire Dave Eve Fred Gertrude'.split()
NEW='Priya Tomas Ines Kwame Yuki Oren Beatriz'.split()
def shuffle_options(q,y,rng):
    head,sep,tail=q.partition('Options:')
    opts=re.findall(r'^\(([A-Z])\) (.*)$',tail,re.M)
    if not sep or len(opts)<2 or not re.fullmatch(r'\([A-Z]\)',y.strip()): return None
    order=list(range(len(opts))); 
    while order==list(range(len(opts))): rng.shuffle(order)
    new=[opts[i][1] for i in order]; old=ord(y.strip()[1])-65
    body='\n'.join(f'({chr(65+j)}) {t}' for j,t in enumerate(new))
    return head+sep+'\n'+body, f'({chr(65+order.index(old))})'
def rename(q,y,rng,names):
    present=[n for n in names if re.search(rf'\b{n}\b',q)]
    if len(present)<2: return None
    pool=rng.sample(NEW+'Lorenzo Hana Mateo Saoirse Dmitri Amara Kenji Farah Nikolai Zanele'.split(),len(present))
    m=dict(zip(present,pool)); f=lambda s:re.sub(r'\b('+'|'.join(present)+r')\b',lambda z:m[z[1]],s)
    return f(q),f(y)
NOUNS='heron finch plover wren kestrel sparrow starling cobalt amber ivory scarlet olive teal violet sedan coupe pickup wagon tractor scooter tram lychee guava quince papaya kumquat persimmon apricot Priya Tomas Ines Kwame Yuki Oren Beatriz'.split()
def objects(q,y,rng):
    m=re.search(r'there are (?:three|five|seven) [\w ]+?: (.*?)\.',q)
    if not m: return None
    items=[re.sub(r'^(and )?(an? |the )?','',x.strip()) for x in re.split(r', | and ',m[1]) if x.strip()]
    heads=[i.split()[0] if len(i.split())>1 else i for i in items]   # 'green book' -> 'green', 'crow' -> 'crow'
    if len(set(heads))!=len(heads): return None
    pool=[w for w in NOUNS if w[0].islower()==heads[0][0].islower() and not re.search(rf'\b{w}\b',q,re.I)]
    new=rng.sample(pool,len(heads))
    mp=dict(zip(heads,new)); f=lambda s:re.sub(r'\b('+'|'.join(map(re.escape,heads))+r')\b',lambda z:mp[z[1]],s)
    return re.sub(r'\ban (?=[^aeiou])','a ',re.sub(r'\ba (?=[aeiou])','an ',f(q))),y
def steps(q,y,rng):
    return re.sub(r'Take (\d+) step',lambda z:f'Take {3*int(z[1])} step',q),y
if __name__=='__main__':
    tot=Counter()
    for f in sorted(glob.glob('sealed/*.json')):
        t=os.path.basename(f)[:-5]; rng=random.Random('perturb-'+t); c=Counter()
        for e in json.load(open(f)):
            q,y=e['input'],e['target']; base=same(solve(q),y)
            s=shuffle_options(q,y,rng)
            if s: c['opt_n']+=1; c['opt_base']+=base; c['opt']+=same(solve(s[0]),s[1])
            names=NAMES if t.startswith('tracking') else re.findall(r'\b([A-Z][a-z]+) (?:lies|tells the truth|says)',q) if t=='web_of_lies' else []
            r=rename(q,y,rng,names) if names else None
            if r: c['name_n']+=1; c['name_base']+=base; c['name']+=same(solve(r[0]),r[1])
            for kind,fn,ok in (('obj',objects,t.startswith('logical_deduction')),('steps',steps,t=='navigate')):
                if ok and (r:=fn(q,y,rng)): c[kind+'_n']+=1; c[kind+'_base']+=base; c[kind]+=same(solve(r[0]),r[1])
        tot.update(c)
        row=' '.join(f"{k} {c[k+'_base']}->{c[k]}/{c[k+'_n']}" for k in ('opt','name','obj','steps') if c[k+'_n'])
        if row: print(f"{t:42} {row}")
    print('TOTAL',' | '.join(f"{k}: {tot[k+'_base']} -> {tot[k]} of {tot[k+'_n']}" for k in ('opt','name','obj','steps')))
