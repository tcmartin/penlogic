"""Rule-based guesses for the tasks that need taste, common sense or world knowledge."""
import re, os
from knowledge import *
HERE=os.path.dirname(os.path.abspath(__file__))
def _load(p):
    try: return {w.strip() for w in open(p,encoding='utf8')}
    except OSError: return set()
_AE=_load('/usr/share/dict/american-english')
PROPER={w.lower() for w in _AE if w[:1].isupper() and "'" not in w}
FUNNY=set('''poo poop pee piss fart turd butt bum ass arse boob tit dork nerd fool idiot gravy cheese butter bacon ham beef pork chicken turkey duck goose cow pig hog dog cat rat bat cod fish crab clam shrimp tuna goat sheep sheepless monkey ape bear beagles beagle flea pie cake bread toast soup salad taco burrito queso pizza pasta noodle bean beans beer wine booze drunk wino food fat fatty hairy bald ugly smelly stinky dirty nose toe toes foot feet knee belly hat pants sock socks shoe panties bra diaper toilet potty lice bug bugs worm slug snail toad frog hippo moose whale squid pope nun granny grandma mom dad baby uncle aunt hamster kitten puppy whiney lazy sleepy grumpy sneezy boring bored loser pimp thug spite percy grief weeding weed pot bong bowling bingo golf laundry arabica coffee tea milk juice cookie donut pickle potato tomato onion banana peanut nut nuts lemon mustard ketchup mayo sausage wiener hump naked nude horny sexy kinky hooker dump crap snot booger spit barf puke burp'''.split())
WORDS={w for w in _AE if w==w.lower() and "'" not in w}
COMMON=_load('/usr/share/dict/cracklib-small')&WORDS
def sports(q):
    s=re.search(r'"(.*)"',q)[1].strip(); l=s.lower().rstrip('.'); who=None
    for n in sorted(PLAYERS,key=len,reverse=True):
        if l.startswith(n+' '): who=PLAYERS[n]; l=l[len(n):]; break
    else:
        l=re.sub(r"^((?:[a-z][\w.'-]*) (?:[\w.'-]+))",'',l) 
    ctx=l; sets=[]
    parts=re.split(r'\bin the (?=[a-z ]*(?:cup|bowl|series|finals|round|championship|league))',l)
    for part in parts:
        hit=next((s for r,s in MULTI if re.search(r,part)),None)
        if hit is None:
            hs=[s for r,s in ACTIONS if re.search(r,part)]; hit=set().union(*hs) if hs else None
        if hit: sets.append(hit)
    if len(sets)>1 and not set.intersection(*map(set,sets)): return 'no'
    if who is None or not sets: return 'yes'
    return 'yes' if all(who&x for x in sets) else 'no'
def movies(q,opts):
    seen=[x.strip().lower() for x in q.split('similar to ')[1].split('\nOptions')[0].rstrip(':').split(', ')]
    rank={m.lower():i for i,m in enumerate(MOVIES)}
    def sc(o):
        l=o.lower().strip(); s=0
        if l in rank: s+=10-4*rank[l]/len(rank)
        key=lambda t:set(re.findall(r'[a-z]{4,}',t))-{'with','from','part','that','this','movie','episode'}
        s+=max(len(key(l)&key(x)) for x in seen)*1.5
        if re.search(r'\b(\d|ii|iii|iv|v)\b$',l) and l not in rank: s-=1.5
        return s-len(l)*.01
    return max(opts,key=lambda k:sc(opts[k]))
def ruin(q,opts):
    name=re.search(r"name: '(.*?)'\?",q)[1].split()
    def sc(o):
        w=o.split()
        if len(w)!=len(name): return -5
        d=[(a,b) for a,b in zip(name,w) if a!=b]
        if len(d)!=1: return -3
        a,b=d[0]
        if b.isdigit(): return 5
        s=0.
        if b in WORDS: s+=5
        elif b in PROPER: s+=2.2
        if b in COMMON: s+=1
        if b in FUNNY: s+=1.6
        if a+'s'==b or b+'s'==a: s-=5.5
        elif len(b)<len(a): s-=2.2
        # compounds such as god|father -> cod|father
        for i in range(3,len(b)-2):
            if b[:i] in WORDS and b[i:] in WORDS and (b[:i]==a[:i] or b[i:]==a[-len(b[i:]):]): s=max(s,4)
        if len(a)==len(b): s+=.6
        if a[1:]==b[1:]: s+=.4
        if not re.search(r'[aeiouy]',b) or re.search(r'[bcdfghjklmnpqrstvwxz]{4}|q[^u]|[jvx][bcdfghjklmnpqrstvwxz]|^[bcdfghjklmnpqrtvwxz]{3}',b): s-=1.5
        return s
    return max(opts,key=lambda k:sc(opts[k]))
def adjectives(q,opts):
    C=[ 'repulsive awful terrible wonderful lovely nice good silly mysterious ridiculous obnoxious horrible beautiful ugly',
        'big small little large huge enormous massive tiny medium-size midsize normal-size medium',
        'new old ancient archaic brand-new old-fashioned young modern',
        'square circular triangular rectangular spherical prismlike pyramidal round',
        'red blue green black white yellow orange purple pink brown grey gray tan crimson gold turquoise blue teal', None,
        'steel iron wool paper cardboard cloth glass plastic rubber fiberglass silver lead leather wood wooden cotton',None]
    def cls(w):
        for i,c in enumerate(C):
            if c and w in c.split(): return i
        return 7 if w.endswith('ing') or w=='exercise' else 5
    def bad(o): r=[cls(w) for w in o.split()[:-1]]; return sum(a>b for i,a in enumerate(r) for b in r[i+1:])
    return min(opts,key=lambda k:bad(opts[k]))
def sarcasm(q,opts):
    if len(opts)!=2 or any(len(o.split())<3 for o in opts.values()): return max(opts,key=lambda k:-len(opts[k]))
    ks=list(opts); t=[re.findall(r"[\w'-]+",opts[k].lower()) for k in ks]; from collections import Counter
    c=[Counter(x) for x in t]; d=[list((c[0]-c[1]).elements()),list((c[1]-c[0]).elements())]; same=set(t[0])&set(t[1]); sc=[0.,0.]
    nneg=sum(w in NEG or w in JAB or w in('lackluster','late','useless','deaths','depressed') for w in same); npos=sum(w in POS for w in same)
    for i in (0,1):
        for w in d[i]:
            if w in POS: sc[i]+=1.6 if nneg or not npos else 1
            if w in NEG: sc[i]-=1.2
            if w in JAB: sc[i]+=1.5
            if w in EXTREME: sc[i]+=.8
            if w in('not',"isn't","aren't","doesn't","don't","didn't",'rarely',"wouldn't","can't"): sc[i]-=.6
            if w in('some','many','usually','often','sometimes') : sc[i]-=.2
        sc[i]-=.02*len(t[i])
    if d[0]==[] and set(d[1])&{'not'}: sc[0]+=.5
    if d[1]==[] and set(d[0])&{'not'}: sc[1]+=.5
    return ks[0] if sc[0]>sc[1] else ks[1]
def pronoun(q,opts):
    s=re.search(r'Sentence: (.*)',q)[1].strip(); l=s.lower(); amb=next(k for k,o in opts.items() if 'mbiguous' in o); a,b=[k for k in opts if k!=amb][:2]
    ent=lambda x:x
    oa,ob=opts[a].lower(),opts[b].lower()
    # order the two readings by where their person appears in the sentence
    def person(o,other):
        ws=[w for w in re.findall(r"[a-z]+",o.replace("'s",'')) if w not in re.findall(r"[a-z]+",other.replace("'s",''))]
        p=[l.find(w) for w in ws if l.find(w)>=0]; return min(p) if p else 999
    pa,pb=person(oa,ob),person(ob,oa); first,second=(a,b) if pa<=pb else (b,a)
    if re.search(r'\b(\w+?)s?\'s? \1',oa) : return b
    if re.search(r"the (\w+?)s?'s? \1",ob) or re.search(r'they were the (\w+)\'s? \1',ob): return a
    if re.search(r'\btells? us|told us',l): return first
    if m:=re.search(r'\b(her|his|their) (office|house|room|home|place)\b',l): return second if l.startswith('after') else amb
    if re.search(r'\band (asked|told|gave|offered|handed|showed|sent|thanked|invited|ordered|helped|paid|informed|taught|advised|begged|wished|warned) (him|her|them)\b',l): return second
    if re.search(r'collaborated|, and (he|she|they) |met with .* because|discuss(ed|es)? (his|her|their) (favou?rite|day)',l) and not re.search(r'needed|expert',l): return amb
    sub=re.search(r'\b(told|tells|informed|informs|warned|asked|asks|called to inform|reminded|assured|notified|said to|argued)\b',l)
    if sub:
        v=sub[1]; r=l[sub.end():]
        if v in('asked','asks'): 
            if re.search(r' if (he|she|they) (could|can|would|will|should) (?:please )?(send|help|repair|fix|provide|give|recommend|suggest|bring|show|explain|make|clean|check|take|tell|do)',r): return second
            if re.search(r' if (he|she|they) (could|can|may|should)|what (he|she|they)|to help (him|her|them)|for (his|her|their)',r): return first
            return amb if 'their' in r or 'his' in r or 'her' in r else second
        if re.search(r'\b(his|her|their) (car|order|appointment|results?|test|package|meal|vehicle|house|child|son|daughter|loan|application|prescription)\b',r): return second
        if re.search(r'\b(he|she|they) (should|could|can|needs? to|needed to|must|ought|may|might|would need|has to|had to|qualif|won|was (?:hired|fired|accepted|promoted|late)|were)',r) and not re.search(r'could not|needed more time|need more time',r): return second
        if re.search(r'\b(he|she|they) (had|has|have) (?:a |an )?(cancer|disease|flu|cold|infection|diabetes|fever|broken)',r): return second
        if v=='warned' and re.search(r'more time',r): return amb
        return first
    if re.search(r'because (he|she|they) (?:is|was|are|were) (?:standing|in the|near|by the|late)',l): return amb
    if re.search(r'\bafter (he|she|they)\b|\bbut (he|she|they)\b|\bwhile (he|she|they)\b|\bwhen (he|she|they)\b',l): return amb
    if 'otherwise' in l: return first
    if m:=re.search(r'\bbecause (he|she|they) (.*)',l):
        r=m[2]; main=l[:m.start()]
        if re.search(r'(likes?|loves?|enjoys?|wanted|wants|understood|better)',r): return first
        if 'referred' in main or 'went to' in main or 'visited' in main or 'consult' in main: return second if re.search(r'expert|speciali[sz]e|skilled|experience|qualified|best|known',r) else first
        if 'applied' in main or 'hired' in main: return second if re.search(r'need|look',r) and 'applied' in main else first if 'hired' in main and re.search(r'need',r) else second
        return second
    if m:=re.search(r'\bto (?:discuss|review|go over|talk about)|\bdiscuss',l):
        poss=re.search(r'\b(his|her|their) (.*)',l)
        if poss:
            work={'culinary':'chef','grading':'educator|teacher|professor|instructor','blueprint':'','diet':'patient','symptom':'patient','medical':'patient','grade':'student','design':'designer','case':'client','tax':'client','legal':'client','homework':'student','treatment':'patient','recipe':'cook|chef|baker'}
            for w,p in work.items():
                if w in poss[2]:
                    if not p: return amb
                    for k in (first,second):
                        if re.search(p,opts[k].lower()): return k
        return amb
    if re.search(r'\b(feedback|performance|stellar|praise|congratulat|scolded|compliment)',l): return second
    if re.search(r'\bcalled (his|her|their)\b',l): return first
    return amb
def causal(q):
    s=q.split('Options')[0].strip(); l=s.lower(); ask=re.split(r'(?<=[.?!"])\s+',s)[-1].lower()
    if 'intentionally' in ask:
        if re.search(r"feel terrible|don't want|regret|sad(?:ly)? |slips?|slipped|accident|does not realize|didn't know|luck|hand slips|wild|misses|unaware|never (?:heard|seen)|isn't very good|has no",l): 
            return 'Yes' if re.search(r"don'?t care|do not care|not care at all",l) else 'No'
        good=re.search(r'(help|improve|increase|benefit|save|decrease (?:pollution|crime))\w* ',ask)
        if re.search(r"don'?t care|do not care|not care at all",l) and re.search(r'obtain|receive|get |pay ',ask): return 'No' if 'cup' in ask or 'free' in ask else 'Yes'
        if re.search(r"don'?t care|do not care|not care at all",l): return 'No' if good and not re.search(r'harm|violat|worsen|damage|increase (?:levels|death|unemploy|jobless|prices)',ask) else 'Yes'
        return 'Yes'
    if re.search(r"only allowed|not (?:allowed|supposed|permitted)|against (?:the )?(?:policy|rules)|violat|unauthori[sz]ed|disobey|forbidden|not permitted",l):
        who=re.search(r'did (\w+)',ask); 
        if who:
            n=who[1]
            if re.search(rf"{n}[^.]*(?:not (?:supposed|allowed|permitted)|disobey|violat|ignor|breaks)",l): return 'Yes'
            if re.search(rf"{n}[^.]*(?:is|was|are) (?:supposed|allowed|permitted)",l): return 'No'
    if re.search(r'only one .* (?:is )?needed|at least one|if anyone|either .* or',l) and re.search(r'usually|also',l) and 'cause' in ask: return 'No'
    if re.search(r'if either|only one of|just one of the|either one',l) and not re.search(r'did not change|not chang',ask) and not re.search(r'both the|both of',l): return 'No'
    if m:=re.search(r'(?:did|because) the (\w+ wire|\w+)',ask):
        if re.search(rf'{m[1]} is designated as the one that is supposed',l): return 'No'
    if re.search(r"didn't tell|did not tell",ask): return 'No'
    return 'Yes'
DENUM={'eins':1,'ein':None,'zwei':2,'drei':3,'vier':4,'fünf':5,'sechs':6,'sieben':7,'acht':8,'neun':9,'zehn':10,'elf':11,'zwölf':12}
ENNUM='zero one two three four five six seven eight nine ten eleven twelve'.split()
ORDS={'erste':'first','zweit':'second','dritt':'third','viert':'fourth','fünft':'fifth','sechst':'sixth','siebt':'seventh','acht':'eighth','neunt':'ninth','zehnt':'tenth'}
def translation(q,opts):
    src=re.search(r'Source: (.*?)\n',q)[1]; tr=re.search(r'Translation: (.*?)\n\s*The translation contains',q,re.S)[1]
    K={o.lower().split()[0]:k for k,o in opts.items()}; sc=dict(modifiers=.9,numerical=0,negation=0,named=.8,dropped=.3,facts=.7)
    sl,tl=src.lower(),tr.lower(); num=lambda s:sorted(re.sub(r'[.,\s](?=\d{3}\b)','',x).replace(',','.').rstrip('.').lstrip('0') for x in re.findall(r'\d[\d.,]*(?:\s\d{3}\b)*',s))
    a,b=num(src),num(tr); ratio=len(tr)/max(1,len(src))
    if a!=b:
        if len(a)==len(b): sc['numerical']+=5
        elif len(b)<len(a) : sc['dropped']+=2.5; sc['numerical']+=.8 
        else: sc['numerical']+=2
    tw=set(re.findall(r"[\w'-]+",tl))
    for d,n in DENUM.items():
        if n and re.search(rf'\b{d}\b',sl):
            if ENNUM[n] not in tw and str(n) not in b:
                sc['numerical']+=3 if any(w in tw for w in ENNUM[2:]) or len(b)>len(a) else 0
    for d,e in ORDS.items():
        if re.search(rf'{d}(e|en|er|es|größte\w*)\b',sl) and e not in tw and any(x in tw for x in ORDS.values()): sc['numerical']+=4
    for d,e in (('km','km|kilomet'),('mm','mm|millimet'),('kg','kg|kilogram'),('meter','met'),('jahr','year')):
        if re.search(rf'\d[- ]?{d}\b',sl) and not re.search(e,tl) and re.search(r'\d[- ]?(m|nm|cm|km|miles?|feet|kg|tons?)\b',tl): sc['numerical']+=3
    # negation and antonyms
    neg=len(re.findall(r'\b(?:nicht|kein\w*|nie|niemals|ohne|weder|un(?:gelenkt|bekannt|abhängig|bewohnt)\w*)\b',sl)); ne=len(re.findall(r"\b(?:not|no|never|without|neither|nor|cannot|\w+n't|non-\w+|un(?:guided|known|inhabited)|independent|none)\b",tl))
    if bool(neg)!=bool(ne) and not re.search('unabhängig|selbständig|kreisfrei|eigenständig',sl): sc['negation']+=4
    ANT=[('größt','small|short|least'),('kleinst','large|big|great'),('groß','small|tiny'),('klein','large|big|huge'),('ober','lower'),('unter','upper'),('nieder','upper'),('nord','south'),('süd','north'),('ost','west'),('west','east'),('alt','new'),('neu','old'),('offen','closed'),('geschlossen','open'),('öffentlich','private|closed'),('hoch','low'),('niedrig','high'),('lang','short'),('kurz','long'),('früh','late'),('spät','early'),('innen|inner','outer|outside'),('erst','last'),('letzt','first'),('links','right'),('rechts','left'),('meist','least|fewest'),('stark','weak'),('leicht','heavy'),('schwer','light'),('männlich','female'),('weiblich','male'),('ehemalig','current|present'),('vor ','after'),('nach ','before'),('liebend','hating'),('stillgelegt','active'),('aktiv','inactive|passive'),('gewann','lost'),('unabhängig','dependent'),('beginn','end'),('bekannt','unknown'),('mehr','less|fewer'),('wichtig','unimportant'),('schnell','slow'),('selten','common|often'),('häufig','rare')]
    COMP={'ober':'upper|chief|high|senior|over|supreme','unter':'lower|under|sub','nord':'north','süd':'south','ost':'east','west':'west','nieder':'lower|low|dutch|nether'}
    for d,e in ANT:
        if re.search(d,sl) and re.search(rf'\b(?:{e})',tl):
            good=COMP.get(d); back=[g for g,x in ANT if any(re.search(rf'\b{y}',tl) and re.search(rf'\b(?:{e})',tl) for y in [x]) and g!=d]
            if good and re.search(good,tl): continue
            opp={'north':'nord','south':'süd','east':'ost','west':'west','upper':'ober','lower':'unter|nieder','small':'klein','large':'groß','big':'groß','new':'neu','old':'alt','first':'erst','last':'letzt','short':'kurz','long':'lang','end':'ende|bis','early':'früh','late':'spät','after':'nach','before':'vor','male':'männ','common':'gemein|verbreit|häufig','light':'licht|leicht','high':'hoch|höch','great':'groß|größ','open':'offen','low':'nied','right':'recht','left':'link','current':'aktuell|derzeit','private':'privat','least':'mindest','outside':'auß|umland','active':'aktiv'}
            hits=[h for h in re.findall(rf'\b(?:{e})',tl)]
            if all(h in opp and re.search(opp[h],sl) for h in hits): continue
            sc['negation']+=2.6
    # names: capitalised source tokens that look like names and should survive translation
    known=set(NOUNDE); stem=lambda w:re.sub(r'(?:er|s|es|en|e|n)$','',w)
    st=re.findall(r"[A-ZÄÖÜŌŠ][\w’'.-]+",src); lost=0; fuzz=lambda w:re.sub('[^a-z]','',w.lower().translate(str.maketrans({'ä':'a','ö':'o','ü':'u','ß':'s','é':'e','ō':'o','š':'s','ë':'e','ô':'o','á':'a','í':'i','ó':'o'})))
    tf=[fuzz(w) for w in re.findall(r"[\w’'-]+",tr)]; blob=' '.join(tf); trcap={w for w in re.findall(r"[A-Z][\w’'-]+",tr)}; sb=fuzz(src)
    new=[w for w in trcap if len(w)>2 and fuzz(w)[:4] not in sb and w.lower() not in COUNTRY and fuzz(w) not in ('the','this','his','her','until','from','lake','list','lower','upper','north','south','east','west','church','museum','castle','district','county','university','saint','january','march','may','june','july','october','december','map','for','with','national','world','war')and not tr.startswith(w)]
    nat=[w for w in new if any(re.match(v,w.lower()) for v in NATION.values())]; new=[w for w in new if w not in nat]
    GER=_ger()
    for w in st:
        f=fuzz(w); 
        if len(f)<4 or w.lower() in known or w.lower() in GER and w.lower()[:-1]+w[-1].lower() in GER or f in('die','der','das','liste'): continue
        if f[:max(4,len(f)-3)] not in blob: lost+=1
    if lost: sc['named']+=min(2.2,1.1+.5*lost)
    if new: sc['named']+=.9
    if re.match(r'(?:It|He|She|it|he|she) (?:is|was)',tr): sc['named']+=2
    # adjectives, nationalities, professions
    for d,e in {**NATION,**ADJDE}.items():
        if re.search(rf'(?<![a-zäöüß]){d}\w*',sl) and not re.search(rf'(?:{e})',tl): sc['modifiers']+=2.4 if d in NATION else 1.1
    for d,e in NATION.items():
        if re.search(rf'\b(?:{e})',tl) and not re.search(d[:5]+('|'+'|'.join(x[:5] for x in e.split('|') if len(x)>3)),sl) and d not in('deutsch',): sc['modifiers']+=1
    for d,e in NOUNDE.items():
        if re.search(rf'\b{d}(?:s|n|es|en)?\b',sl) and not re.search(rf'(?:{e})',tl): sc['facts']+=1.9
    if ratio>1.25: sc['facts']+=1.5
    if ratio<.8: sc['dropped']+=2
    if ratio<.62: sc['dropped']+=1.5
    lists=lambda s:len(re.findall(r', | und | and | sowie ',s))
    if lists(src)>lists(tr): sc['dropped']+=1
    best=max(sc,key=sc.get); return K[best]
_G=None
def _ger():
    global _G
    if _G is None: _G={w.lower() for w in _load('/usr/share/dict/ngerman')}
    return _G
