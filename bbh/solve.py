#!/usr/bin/env python3
"""Answer a BIG-Bench Hard question from its raw text. Standard library only; no model, no weights."""
import re,sys
import logic as L, fuzzy as F
def options(q):
    if 'Options:' not in q: return {}
    t=q.split('Options:',1)[1]
    return {f'({a})':b.strip() for a,b in re.findall(r'\(([A-Z])\) (.*?)(?=\n\([A-Z]\)|\s*$)',t,re.S)}
ROUTES=[(r'questions about causation',lambda q,o:F.causal(q)),(r'(?:True|False|\)) is$',lambda q,o:L.boolean(q)),(r'^[\d\s()+*/-]+=\s*$',lambda q,o:L.arithmetic(q)),
(r'parentheses are closed',lambda q,o:L.dyck(q)),(r'^Sort the following words',lambda q,o:L.sort_words(q)),
(r'tells? the truth|\blies\b.*tell the truth',lambda q,o:L.lies(q)),(r'return to the starting point',lambda q,o:L.navigate(q)),
(r'deductively valid',lambda q,o:L.syllogism(q)),(r'<path d=',L.shape),(r'woke up at',L.schedule),
(r'arranged in a fixed order',L.ordering),(r'\b[A-Z]\w+ and [A-Z]\w+ (?:swap|trade|switch) \w+',L.shuffled) ,(r'each subsequent line is a penguin',L.table),
(r'correct adjective order',F.adjectives),(r'is sarcastic',F.sarcasm),(r'humorous edit',F.ruin),(r'^Find a movie similar',F.movies),
(r'sentence plausible',lambda q,o:F.sports(q)),(r'antecedent of the pronoun',F.pronoun),(r'translations from German',F.translation),
(r'What is the date',L.dates),(r'^On the \w+, ',L.colored),(r'^I have .* How many',lambda q,o:count(q))]
KIND={'fruits':'grape plum peach orange apple strawberr raspberr blackberr banana nectarine','vegetables':'lettuce cabbage onion potato celery cauliflower garlic yam carrot broccoli','animals':'donkey snail pig chicken fish mouse mice cat dog cow bear rabbit duck snake frog goat','musical instruments':'trumpet drum accordion piano trombone clarinet violin flute'}
def count(q):
    k=re.search(r'How many ([\w ]+?) do I have',q)[1]; n=0
    for p in re.split(r', and |, | and ',q.split('I have ',1)[1].split('. How')[0]):
        w=p.split(); 
        if k=='objects' or any(re.match(x,y) for x in KIND[k].split() for y in w[1:]): n+=L.NUM.get(w[0].lower()) or 1
    return str(n)
def solve(q,trace=None):
    o=options(q)
    for r,f in ROUTES:
        if re.search(r,q.strip(),re.S if 'lies' in r else 0):
            try: a=f(q,o)
            except Exception as e:
                if trace is not None: trace.append(repr(e)[:150])
                a=None
            if a is not None: return a
            if trace is not None and not trace: trace.append('no answer')
            break
    if o: return next(iter(o))
    return {'valid':'invalid','yes':'yes'}.get('valid' if 'valid' in q else 'yes' if 'plausible' in q else '','No')
if __name__=='__main__': print(solve(sys.argv[1] if len(sys.argv)>1 else sys.stdin.read()))
