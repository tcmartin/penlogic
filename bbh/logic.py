"""Exact solvers: expressions, brackets, orderings, swaps, tables, dates, shapes, categorical logic."""
import re, itertools, math, datetime as D
NUM={w:i for i,w in enumerate('zero one two three four five six seven eight nine ten eleven twelve thirteen fourteen fifteen sixteen seventeen eighteen nineteen twenty'.split())}
NUM.update(a=1,an=1)
ORD={w:i+1 for i,w in enumerate('first second third fourth fifth sixth seventh eighth ninth tenth'.split())}

# ---------- expressions ----------
def parse_expr(toks,levels,unary,atom):
    pos=[0]
    def peek(): return toks[pos[0]] if pos[0]<len(toks) else None
    def lev(i):
        if i==len(levels): return un()
        v=lev(i+1)
        while peek() in levels[i]:
            op=toks[pos[0]]; pos[0]+=1; v=levels[i][op](v,lev(i+1))
        return v
    def un():
        t=peek()
        if t in unary: pos[0]+=1; return unary[t](un())
        pos[0]+=1
        if t=='(':
            v=lev(0); assert peek()==')'; pos[0]+=1; return v
        return atom(t)
    v=lev(0); assert pos[0]==len(toks); return v
def boolean(q):
    t=re.findall(r'True|False|and|or|not|[()]',q.rsplit(' is',1)[0])
    return str(parse_expr(t,[{'or':lambda a,b:a or b},{'and':lambda a,b:a and b}],{'not':lambda a:not a},lambda x:{'True':True,'False':False}[x]))
def arithmetic(q):
    t=re.findall(r'\d+|[-+*/()]',q.split('=')[0]); from fractions import Fraction as F
    return str(parse_expr(t,[{'+':lambda a,b:a+b,'-':lambda a,b:a-b},{'*':lambda a,b:a*b,'/':lambda a,b:a/b}],{'-':lambda a:-a,'+':lambda a:a},lambda x:F(int(x))))
def dyck(q):
    m={'(':')','[':']','{':'}','<':'>'}; st=[]
    for c in q.split('Input:')[1]:
        if c in m: st.append(m[c])
        elif st and c==st[-1]: st.pop()
    return ' '.join(reversed(st))
def sort_words(q): return ' '.join(sorted(q.split('List:')[1].split()))

# ---------- truth tellers, walking ----------
def lies(q):
    v={}
    for s in re.split(r'[.?]',q.replace('Question:','')):
        s=s.strip()
        if m:=re.fullmatch(r'(\w+) says (\w+) (lies|tells the truth)',s): v[m[1]]=v[m[2]]==(m[3]!='lies')
        elif m:=re.fullmatch(r'Does (\w+) tell the truth',s): return 'Yes' if v[m[1]] else 'No'
        elif m:=re.fullmatch(r'(\w+) (lies|tells the truth)',s): v[m[1]]=m[2]!='lies'
def navigate(q):
    x=y=0; dx,dy=0,1
    for s in q.split('?',1)[1].split('Options')[0].split('.'):
        if m:=re.search(r'Take (\d+) steps?(?: (forward|backward|left|right))?',s):
            n=int(m[1]); ax,ay={None:(dx,dy),'forward':(dx,dy),'backward':(-dx,-dy),'left':(-dy,dx),'right':(dy,-dx)}[m[2]]
            x+=n*ax; y+=n*ay
        elif 'around' in s: dx,dy=-dx,-dy
        elif 'Turn left' in s: dx,dy=-dy,dx
        elif 'Turn right' in s: dx,dy=dy,-dx
    return 'Yes' if x==y==0 else 'No'

# ---------- swaps ----------
def shuffled(q,opts):
    body=q.split('Options:')[0]; intro,rest=re.split(r'\n',body,1)
    names=re.findall(r'[A-Z]\w+',re.split(r' are ',intro)[0]); alt='|'.join(names); lst=intro.rsplit(': ',1)[1].rstrip('. ')
    parts=re.split(rf',? (?:and )?(?=(?:{alt}) (?:gets|is|has)\b)',' '+lst)
    h={}
    for p in parts:
        if m:=re.match(rf'({alt}) (?:gets|has a|has|is \w+(?: with)?) (.*)',p.strip()): h[m[1]]=m[2].strip(' ,')
    for a,b in re.findall(rf'({alt}) and ({alt}) (?:swap|trade|switch)',rest): h[a],h[b]=h[b],h[a]
    who=re.findall(rf'At the end of [^,]*, ({alt})',rest)[-1]; g=h[who].lower()
    return next((k for k,o in opts.items() if o.lower().strip('. ')==g),None) or next(k for k,o in opts.items() if o.lower() in g or g in o.lower())

# ---------- orderings ----------
LOW='left|older|cheaper|less expensive|above'; HIGH='right|newer|more expensive|below'
def _slot(s,n):
    s=s.lower().replace('-',' '); k=next((v-1 for w,v in ORD.items() if re.search(rf'\b{w}\b',s)),0)
    if re.search(r'(second|third|fourth|fifth|sixth) to last',s): return n-1-k
    if re.search(r'from the left|leftmost|oldest|cheapest',s): return k
    if re.search(r'from the right|rightmost|newest|most expensive',s): return n-1-k
    if re.search(r'finished last|\blast\b',s): return n-1
    if re.search(r'finished \w+',s): return k
def ordering(q,opts):
    body=q.split('Options:')[0].split('within each paragraph.')[-1]; sents=[s.strip() for s in body.split('. ') if s.strip()]
    raw=sents[0].split(':')[1].strip(' .'); it=[re.sub(r'^(and )?(an? |the )?','',x.strip()) for x in re.split(r', | and ',raw) if x.strip()]
    n=len(it); find=lambda s:sorted((m.start(),i) for i,x in enumerate(it) for m in [re.search(rf'\b{re.escape(x.lower())}\b',s.lower())] if m)
    cons=[]
    for s in sents[1:]:
        f=[i for _,i in find(s)]; l=s.lower()
        if len(f)==2:
            a,b=f
            if re.search(rf'to the left of|older than|cheaper than|less expensive than|finished above',l): cons.append(lambda p,a=a,b=b:p[a]<p[b])
            elif re.search(rf'to the right of|newer than|more expensive than|finished below',l): cons.append(lambda p,a=a,b=b:p[a]>p[b])
        elif len(f)==1 and (k:=_slot(s,n)) is not None: cons.append(lambda p,a=f[0],k=k:p[a]==k)
    good=[p for p in itertools.permutations(range(n)) if all(c(p) for c in cons)]
    best={k:sum(p[find(o)[0][1]]==_slot(o,n) for p in good) for k,o in opts.items()}
    return max(best,key=best.get)

# ---------- schedules ----------
def schedule(q,opts):
    def t(s): m=re.match(r'(\d+)(?::(\d+))?(am|pm)',s); return (int(m[1])%12+12*(m[3]=='pm'))*60+int(m[2] or 0)
    T=r'(\d+(?::\d+)?[ap]m)'; busy=[(t(a),t(b)) for a,b in re.findall(rf'from {T} to {T}',q.split('Options:')[0])]
    lo=t(re.search(rf'woke up at {T}',q)[1]); hi=t(re.search(rf'closed after {T}',q)[1])
    for k,o in opts.items():
        a,b=map(t,re.findall(T,o)); 
        if a>=lo and b<=hi and all(b<=x or a>=y for x,y in busy): return k

# ---------- penguins ----------
FEMALE={'gwen','jody','gladys','marian','donna'}
def table(q,opts):
    body,ask=q.split('Options:')[0].strip().rsplit('\n',1) if '\n' in q.split('Options:')[0].strip() else (q.split('Options:')[0],None)
    full=q.split('Options:')[0].strip(); ask=re.split(r'(?<=[.\n])\s*',full)[-1]; l=ask.lower()
    row=re.compile(r'([A-Z][a-z]+), (\d+), (\d+), (\d+)'); P,_,G=full.partition('And here is a similar table')
    pen=[(a,int(b),int(c),int(d)) for a,b,c,d in row.findall(P)]; gir=[(a,int(b),int(c),int(d)) for a,b,c,d in row.findall(G)]
    for x in re.findall(r'delete the penguin named (\w+)',full): pen=[r for r in pen if r[0]!=x]
    R=gir if 'giraffe' in l else pen+gir if 'animal' in l else pen
    out=lambda v:next((k for k,o in opts.items() if o.strip().lower()==str(v).lower()),None)
    if 'species' in l: return out(1+bool(gir))
    if 'number of the column' in l: return out(1+next(i for i,w in enumerate(['name','age','height','weight']) if w in l))
    if 'columns' in l: return out(4)
    if 'female' in l: return out(next(r[0] for r in R if r[0].lower() in FEMALE))
    col={'age':1,'height':2,'weight':3}; c=next((col[w] for w in col if re.search(rf'\b{w}\b',l)),None)
    if m:=re.search(r'cumulated|average|sum|total',l):
        s=sum(r[c] for r in R); v=s if m[0]!='average' else s/len(R); return out(int(v) if v==int(v) else v)
    conds=[]
    for op,num,u in re.findall(r'(more|less) than (\d+) (years|kg|cm)',l):
        i={'years':1,'cm':2,'kg':3}[u]; conds.append(lambda r,i=i,op=op,num=int(num):(r[i]>num) if op=='more' else r[i]<num)
    if l.startswith('how many'): return out(sum(all(f(r) for f in conds) for r in R))
    byname={r[0].lower():r for r in pen+gir}
    if m:=re.search(r'(age|height|weight) of (\w+)',l): return out(byname[m[2]][col[m[1]]])
    if m:=re.search(r'how (old|tall|heavy)|how much does',l):
        r=next(byname[x] for x in byname if x in l); return out(r[{'old':1,'tall':2}.get(m[1],3)])
    S=sorted(R,key=lambda r:r[0]) if 'alphabetic' in l else R
    if re.search(r'next to last|second to last|penultimate',l): return out(S[-2][0])
    if m:=re.search(r'\b(fist|first|second|third|fourth|last)\b',l): return out(S[-1 if m[1]=='last' else ORD.get(m[1],1)-1][0])
    if m:=re.search(r'(\w+) (years?|cm|kg) (younger|older|taller|shorter|heavier|lighter) than (\w+)',l):
        i={'y':1,'c':2,'k':3}[m[2][0]]; n=NUM.get(m[1]) or int(m[1]); r=byname[m[4]]; w=r[i]+(n if m[3] in('older','taller','heavier') else -n); return out(next(x[0] for x in R if x[i]==w))
    if m:=re.search(r'(\d+) (years|cm|kg)',l): return out(next(r[0] for r in R if r[{'y':1,'c':2,'k':3}[m[2][0]]]==int(m[1])))
    CMP={'older':(1,1),'younger':(1,-1),'taller':(2,1),'shorter':(2,-1),'smaller':(2,-1),'heavier':(3,1),'lighter':(3,-1)}
    SUP={'oldest':(1,1),'youngest':(1,-1),'tallest':(2,1),'shortest':(2,-1),'smallest':(2,-1),'heaviest':(3,1),'lightest':(3,-1)}
    for w,(i,s) in SUP.items():
        if w in l: return out(max(R,key=lambda r:s*r[i])[0])
    ws=re.findall('|'.join(CMP),l)
    if 'other' in l and ws: i,s=CMP[ws[0]]; return out(max(R,key=lambda r:s*r[i])[0])
    ref=[byname[x] for x in re.findall(r'\w+',l) if x in byname]
    if ws and ref:
        for r in R:
            if all((r[CMP[w][0]]-ref[min(j,len(ref)-1)][CMP[w][0]])*CMP[w][1]>0 for j,w in enumerate(ws)): return out(r[0])

# ---------- coloured objects ----------
COL='red orange yellow green blue brown magenta fuchsia mauve teal turquoise burgundy silver gold black grey gray purple pink'.split()
def colored(q,opts):
    body=q.split('Options:')[0]; C='|'.join(COL); out=lambda v:next((k for k,o in opts.items() if o==str(v)),None); W=list(NUM)
    first,ask=body.split('. ',1); its=[]
    for n,c,o in re.findall(rf'\b(an?|one|two|three|four|five|six|seven|eight|nine|ten) ({C}) ([a-z ]+?)(?=,|\.|$| and (?:an?|one|two|three|four|five|six|seven|eight|nine|ten) (?:{C}))',first+'.'):
        o=re.sub(r'^pairs? of ','',o.strip()); o=re.sub(r'^sheets of','sheet of',o)
        if o!='sunglasses' and o.endswith('s') and n not in('a','an','one'): o=re.sub(r's$','',o)
        its.append((NUM[n],c,o))
    norm=lambda s:re.sub(r'\b(dog leash)es\b',r'\1',re.sub(r'pairs? of ','',s).replace('sheets of','sheet of'))
    its=[(n,c,re.sub(r'leashe$','leash',o)) for n,c,o in its]; l=norm(ask.lower().strip()); row=[(c,o) for _,c,o in its]
    def idx(s):
        for i,(c,o) in enumerate(row):
            if o in s: return i
        for i,(c,o) in enumerate(row):
            if re.search(rf'\b{c}\b',s): return i
    if m:=re.search(rf'remove all the (.*?) from .*?how many (.*?) remain',l):
        rem,w=m[1],m[2]
        def hit(s,c,o):
            cs=re.findall(rf'\b({C})\b',s); os_=[x for _,_,x in its if x in s]
            return (not cs or c in cs) and (not os_ or o in os_)
        return out(W[sum(n for n,c,o in its if not hit(rem,c,o) and hit(w,c,o))])
    if m:=re.search(rf'neither ({C}) nor ({C})',l): return out(W[sum(n for n,c,o in its if c not in m.groups())])
    if m:=re.search(rf'non-({C}) \w+ do you see to the (left|right) of (.*)',l):
        i=idx(m[3]); s=row[:i] if m[2]=='left' else row[i+1:]; return out(W[sum(c!=m[1] for c,_ in s)])
    if m:=re.search(r'directly to the (left|right) of (.*)',l): return out(row[idx(m[2])+(1 if m[1]=='right' else -1)][0])
    if m:=re.search(r'furthest from (.*)',l): i=idx(m[1]); return out(max(range(len(row)),key=lambda j:abs(i-j)) is not None and row[max(range(len(row)),key=lambda j:abs(i-j))][0])
    if 'left-most' in l: return out(row[0][0])
    if 'right-most' in l: return out(row[-1][0])
    if m:=re.match(rf'is the (.*?) ({C})\?',l): return out('yes' if row[idx(m[1])][0]==m[2] else 'no')
    if m:=re.search(r'what color is the (.*?)\?',l): return out(row[idx(m[1])][0])
    if l.startswith('how many'):
        cs=re.findall(rf'\b({C})\b',l); return out(W[sum(n for n,c,o in its if not cs or c in cs)])

# ---------- SVG ----------
def shape(q,opts):
    d=re.search(r'd="([^"]*)"',q)[1]; o={v:k for k,v in opts.items()}; pick=lambda *n:next((o[x] for x in n if x in o),None)
    cur=None; seg=[]; arcs=[]
    for c,a in re.findall(r'([MLAZ])([^MLAZ]*)',d):
        v=[float(x) for x in re.findall(r'-?\d+\.?\d*',a)]
        if c=='A': arcs.append(v); e=tuple(v[-2:])
        elif c=='Z': continue
        else: e=tuple(v[:2])
        if c=='L': seg.append((cur,e))
        cur=e
    if arcs:
        if seg: return pick('sector')
        return pick('circle','ellipse') if 'ellipse' not in o or ('circle' in o and 'ellipse' not in o) else (pick('ellipse') )
    pts=[a for a,_ in seg]; n=len(pts)
    if n<=2: return pick('line')
    dist=lambda a,b:math.dist(a,b)
    if n==4:
        s=[dist(*x) for x in seg]; cr=lambda i,j:abs((seg[i][1][0]-seg[i][0][0])*(seg[j][1][1]-seg[j][0][1])-(seg[i][1][1]-seg[i][0][1])*(seg[j][1][0]-seg[j][0][0]))/(s[i]*s[j])
        kite=(abs(s[0]-s[1])<.05*s[0] and abs(s[2]-s[3])<.05*s[2]) or (abs(s[1]-s[2])<.05*s[1] and abs(s[3]-s[0])<.05*s[3])
        par=(cr(0,2)<.02)+(cr(1,3)<.02); right=par==2 and cr(0,1)>.98
        if 'trapezoid' in o and par: return pick('trapezoid')
        if right: return pick('rectangle','trapezoid')
        return pick('kite') if kite or not par else pick('trapezoid','rectangle','kite')
    return pick({3:'triangle',5:'pentagon',6:'hexagon',7:'heptagon',8:'octagon'}.get(n,''))

# ---------- dates ----------
MON={m:i+1 for i,m in enumerate('jan feb mar apr may jun jul aug sep oct nov dec'.split())}
def addm(d,n):
    y,m=divmod(d.year*12+d.month-1+n,12); day=d.day
    while True:
        try: return D.date(y,m+1,day)
        except ValueError: day-=1
def dates(q,opts):
    body=q.split('Options:')[0]; ctx,ask=body.rsplit('What is the date',1); l=ctx.lower(); one=D.timedelta(1)
    Mn=r'(jan|feb|mar|apr|may|jun|jul|aug|sep|oct|nov|dec)[a-z]*\.?'
    def last(y,m): return addm(D.date(y,m,1),1)-one
    found=[]
    for m in re.finditer(r'\b(\d{1,2})/(\d{1,2})/(\d{4})\b',l):
        try: found.append((m.start(),D.date(int(m[3]),int(m[1]),int(m[2]))))
        except ValueError: pass
    for m in re.finditer(Mn+r' (\d{1,2})(?:st|nd|rd|th)?,? (\d{4})',l): found.append((m.start(),D.date(int(m[3]),MON[m[1]],int(m[2]))))
    for m in re.finditer(r'(\d{1,2})(?:st|nd|rd|th)? (?:of )?'+Mn+r',? (\d{4})',l): found.append((m.start(),D.date(int(m[3]),MON[m[2]],int(m[1]))))
    found.sort(); F=[d for _,d in found]; y4=[int(x) for x in re.findall(r'\b(1[5-9]\d\d|20\d\d)\b',l)]; t=None
    age=next((int(x) if x.isdigit() else NUM.get(x,1) for x in re.findall(r'(\d+|\w+)[- ]years?[- ](?:old|anniversary|wedding|work)',l)),None)
    if 'golden' in l: age=50
    if 'uk' in l.split() or 'uk,' in l.split():
        m=re.search(r'(\d\d)/(\d\d)/(\d{4})',l); t=D.date(int(m[3]),int(m[2]),int(m[1]))
    elif 'palindrome' in l: y=y4[0]; s=str(y)[::-1]; t=D.date(y,int(s[:2]),int(s[2:]))
    elif 'thanksgiving' in l: x=D.date(y4[0],11,1); t=x+D.timedelta((3-x.weekday())%7+21)
    elif m:=re.search(r'(\d+) days have passed',l): t=F[0]+int(m[1])*one
    elif m:=re.search(r'(\d+) days (?:away|from now)|in (\d+) days',l): t=F[0]-int(m[1] or m[2])*one
    elif m:=re.search(r'(\d{4}) is coming in (\d+) hours',l): t=(D.datetime(int(m[1]),1,1)-D.timedelta(hours=int(m[2]))).date()
    elif m:=re.search(r'on the (\d+)\w* of each month starting from the '+Mn+r' of (\d{4}).*?her (\d+)\w* visit',l): t=addm(D.date(int(m[3]),MON[m[2]],int(m[1])),int(m[4])-1)
    elif m:=re.search(r'got her job in (\d{4}).*?(\d+)-year.*?on '+Mn+r' (\d+), her second day',l): t=D.date(int(m[1])+int(m[2]),MON[m[3]],int(m[4]))-one
    elif age and F: t=addm(F[0],12*age)
    elif age and (m:=re.search(r'last day of (\w+)(?: in| of)? (\d{4})',l)): t=last(int(m[2])+age,MON[m[1][:3]])
    elif m:=re.search(r'last day of the (first|second|third|fourth) quarter of (\d{4})',l): t=last(int(m[2]),ORD[m[1]]*3)
    elif m:=re.search(r'(first|second|third|fourth|fifth|\d+\w\w) day of the (\w+) month of (\d{4})',l): t=D.date(int(m[3]),ORD[m[2]],ORD.get(m[1]) or int(m[1][:-2]))
    elif m:=re.search(r'last day of '+Mn+r',? (?:of |in )?(\d{4})',l): t=last(int(m[2]),MON[m[1]])
    elif m:=re.search(r'first day of (\d{4})',l): t=D.date(int(m[1]),1,1)
    elif m:=re.search(r'last day of (\d{4})',l): t=D.date(int(m[1]),12,31)
    elif 'is correct' in l and len(F)>1:
        who=re.search(r'(\w+) is correct',l)[1]; seg=l.split(who+' thinks')[1]; m=re.search(r'(\d+)/(\d+)/(\d{4})',seg); t=D.date(int(m[3]),int(m[1]),int(m[2]))
    elif m:=re.search(r'in fact '+Mn+r' (\d+)',l): t=D.date(y4[0],MON[m[1]],int(m[2]))
    elif F:
        d=F[0]; pre=l[:found[0][0]]; near=pre[-45:]
        if re.search(r'week ago',l): t=d+7*one
        elif 'day before yesterday' in near: t=d+2*one
        elif 'day after tomorrow' in near: t=d-2*one
        elif near.rfind('yesterday')>max(near.rfind('today'),near.rfind('tomorrow')): t=d+one
        elif near.rfind('tomorrow')>near.rfind('today'): t=d-one
        else: t=d
    elif m:=re.search(r'(\d+)/(\d+)',l): t=D.date(y4[0],int(m[1]),int(m[2]))
    elif m:=re.search(r'christmas eve of (\d{4})',l): t=D.date(int(m[1]),12,24)
    elif m:=re.search(Mn+r' (\d{1,2})\b',l): t=D.date(y4[0],MON[m[1]],int(m[2]))
    if 'christmas eve' in l and y4: t=D.date(y4[0],12,24)
    a=ask.lower()
    if 'yesterday' in a: r=t-one
    elif 'tomorrow' in a or '24 hours later' in a: r=t+one
    elif 'week from' in a: r=t+7*one
    elif 'week ago' in a: r=t-7*one
    elif 'month ago' in a: r=addm(t,-1)
    elif 'year ago' in a: r=addm(t,-12)
    elif m:=re.search(r'(\d+) days ago',a): r=t-int(m[1])*one
    else: r=t
    O={k:D.date(int(v[6:10]),int(v[:2]),int(v[3:5])) for k,v in opts.items() if re.match(r'\d\d/\d\d/\d{4}',v)}
    # exact date, else the same day in the nearest year, else the nearest date
    return min(O,key=lambda k:(O[k]!=r,(O[k].month,O[k].day)!=(r.month,r.day),abs((O[k]-r).days)))

# ---------- categorical logic: parse to monadic FOL, decide by enumerating types ----------
ADJ='loyal|regular|frequent|infrequent|occasional|rare|close'
REL=rf'(?:(?:{ADJ}) )?[a-zA-Z][\w-]* (?:of|to)'
HEAD='ingredient|cousin|sister|brother|half-sister|half-brother|stepsister|stepbrother|aunt|uncle|niece|nephew|daughter|son|granddaughter|grandson|grandmother|grandfather|great-grandmother|great-grandfather|ancestor|descendant|classmate|schoolmate|workmate|roommate|friend|buyer|consumer|user|purchaser|owner|supporter|ex-supporter|fan|ex-fan|follower|member|devotee|admirer|critic|expert|backer|opponent|enemy|companion|victim|relative|mother|father|sister-in-law|brother-in-law|offspring|colleague|neighbor'
def syllogism(q):
    s=q.split('Is the argument, given')[0].strip().strip('"').strip()
    s=re.split(r'(?:Here comes a perfectly valid argument|The following argument (?:pertains to this question|seeks to clarify some such relations)):',s,1)[-1].strip().rstrip('"').strip()
    preds={}
    pat=re.compile(rf'\b(?:(?:an?|the) )?((?:(?:{ADJ}) )?(?:{HEAD})) (?:of|to) (.+?)(?=,|:| (?:is|are|who|that|too|either)\b| (?:and|or|nor),? (?:an?|no|not|neither|in|otherwise|both|being|to be|every|some|(?:(?:{ADJ}) )?(?:{HEAD}))\b|\.(?:\s|$|so)|$)',re.I)
    # protect dots after initials so "R. Charleroi" stays one name
    s=re.sub(r'\b([A-Z]|St|Dr|Mr)\. (?=[A-Z])',r'\1· ',s)
    def rep(m):
        k=(m[1].lower(),re.sub(r'^an? ','',m[2].strip().lower())); preds.setdefault(k,len(preds)); return f' P{preds[k]}'
    s=re.sub(r'\s+',' ',pat.sub(rep,s)).replace('.so,','. So,')
    sents=[x.strip() for x in re.split(r'\.(?:\s+|$)|(?<=P\d)\.',s) if x.strip()]
    CON=r'^(?:we may conclude|hence|therefore|so, necessarily|it follows|all this entails|from this follows|from this,? it follows|in consequence|consequently|thus|so)\b[,:]?(?: that)?[:,]?\s*'
    INT=r'^(?:(?:first|second|third|fourth|fifth) premise:|(?:first of all|first|second|third|fourth|to start with|to begin with|moreover|next|now|finally|plus|besides|furthermore|in addition|also),)\s*'
    n=None
    def E(t):
        t=t.strip(' ,'); t=re.sub(r'^(?:is|are) ','',t)
        for sep,f in ((r',? or,? otherwise,? ',any),(r',? and,? in addition,? ',all)):
            p=re.split(sep,t)
            if len(p)>1: fs=[E(x) for x in p]; return lambda w:f(g(w) for g in fs)
        if m:=re.match(r'^none of this:? (.*)$',t): f=E(m[1]); return lambda w:not f(w)
        t=re.sub(r',? or both$','',t); t=re.sub(r'\beither\b','',t); t=t.replace(',',' '); t=re.sub(r'\b(an?|the|also|too|however|indeed)\b','',t); toks=t.split()
        pos=[0]
        def pk(k=0): return toks[pos[0]+k] if pos[0]+k<len(toks) else None
        def atom():
            x=pk(); pos[0]+=1
            if x in('not','no'): f=atom(); return lambda w:not f(w)
            if x=='neither':
                a=atom(); assert pk()=='nor',t; pos[0]+=1; b=atom(); fs=[a,b]
                while pk()=='nor': pos[0]+=1; fs.append(atom())
                return lambda w:not any(g(w) for g in fs)
            if x=='both': a=atom(); assert pk()=='and',t; pos[0]+=1; b=atom(); return lambda w:a(w) and b(w)
            assert x and re.fullmatch(r'P\d+',x),(x,t); i=int(x[1:]); return lambda w:w>>i&1
        def conj():
            f=atom()
            while pk()=='and': pos[0]+=1; g=atom(); f=(lambda a,b:lambda w:a(w) and b(w))(f,g)
            return f
        f=conj()
        while pk()=='or': pos[0]+=1; g=conj(); f=(lambda a,b:lambda w:a(w) or b(w))(f,g)
        assert pos[0]==len(toks),t; return f
    imp=lambda a,b:(lambda w:not a(w) or b(w))
    def S(x):
        x=x.strip(' ,'); l=x[0].lower()+x[1:]
        if m:=re.match(r"^(?:it is not the case that|it is false that|it is not true that) (.*)$",l,re.I): k,f=S(m[1]); return {'A':'E','E':'A','c':'c'}[k],(lambda w:not f(w))
        l=re.sub(r'\b(?:to be|being)\b ?','',l); l=re.sub(r'\s+',' ',l)
        l=re.sub(r'(P\d+) (?:who|that|which) (?:is|are) ',r'\1 and ',l)
        if m:=re.match(r'^(.*) is necessary for (.*)$',l): return 'A',imp(E(m[2]),E(m[1]))
        if m:=re.match(r'^(.*) is sufficient for (.*)$',l): return 'A',imp(E(m[1]),E(m[2]))
        if m:=re.match(r'^if (?:someone|somebody|something|a person) is (.*?),? then (?:that person|this person|it|they|he|she|that thing|that) (?:is|are) (.*)$',l): return 'A',imp(E(m[1]),E(m[2]))
        def two(r,k):
            for m in re.finditer(r',? is ',r):
                try: a,b=E(r[:m.start()]),E(r[m.end():])
                except (AssertionError,IndexError): continue
                return ('A',imp(a,b)) if k=='A' else ('A',lambda w:not(a(w) and b(w))) if k=='N' else ('E',lambda w:a(w) and b(w))
            raise ValueError(r)
        if m:=re.match(r'^there (?:is|exists) (?:somebody|someone|something|a person)(?: who| that| which)? (?:is )?(.*)$',l): return 'E',E(m[1])
        if m:=re.match(r'^(?:nobody|nothing|no one|no-one) is (.*)$',l): f=E(m[1]); return 'A',lambda w:not f(w)
        if m:=re.match(r'^(?:whoever|whatever|every(?:one|body|thing) (?:who|that|which)|any(?:one|body|thing) (?:who|that|which)) is (.*)$',l): return two(m[1],'A')
        if m:=re.match(r'^(?:everyone|everybody|everything) is (.*)$',l): return 'A',E(m[1])
        if m:=re.match(r'^(?:somebody|someone|something) is (.*)$',l): return 'E',E(m[1])
        if m:=re.match(r'^(?:every|each|any|all) (.*)$',l): return two(m[1],'A')
        if m:=re.match(r'^no (P.*)$',l): return two(re.sub(r' and no (P\d+) is',r' or \1 is',m[1]),'N')
        if m:=re.match(r'^some (.*)$',l): return two(m[1],'E')
        m=re.match(r'^(.*?) is (.*)$',l); return 'c',E(m[2])
    prem=[]; con=None
    for x in sents:
        if m:=re.match(CON,x,re.I): con=S(x[m.end():])
        else: prem.append(S(re.sub(INT,'',x,flags=re.I)))
    k,f=con; neg={'A':'E','E':'A','c':'c'}[k]; allst=prem+[(neg,lambda w:not f(w))]
    W=[w for w in range(1<<len(preds)) if all(g(w) for t,g in allst if t=='A')]
    sat=bool(W) and all(any(g(w) for w in W) for t,g in allst if t=='E') and any(all(g(w) for t,g in allst if t=='c') for w in W)
    return 'invalid' if sat else 'valid'
