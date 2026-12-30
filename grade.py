"""Shared grader. Lenient on format, so the LLM is not marked down for wording."""
import re
def norm(s): return re.sub(r'\s+',' ',s.strip().strip('."*`').strip()).lower()
def extract(text,target):
    t=text.split('</think>')[-1]
    parts=re.split(r'answer is:?|answer:',t,flags=re.I)
    tail=parts[-1] if len(parts)>1 else t
    tail=tail.replace('**','').replace('$','').replace('\\boxed','')
    if re.fullmatch(r'\([A-Z]\)',target):
        for s,pick in ((tail,0),(t,-1)):
            m=re.findall(r'\(([A-Z])\)',s) or re.findall(r'\b([A-R])\b(?=[\s.):]|$)',s)
            if m: return f'({m[pick]})'.lower()
        return ''
    w=norm(target)
    if w in('yes','no','true','false','valid','invalid'):
        pool={'yes':'yes|no','no':'yes|no','true':'true|false','false':'true|false','valid':'valid|invalid','invalid':'valid|invalid'}[w]
        for s,pick in ((tail,0),(t,-1)):
            m=re.findall(rf'\b({pool})\b',s.lower())
            if m: return m[pick]
        return ''
    if re.fullmatch(r'-?\d+',w):
        m=re.findall(r'-?\d+',tail.replace(',',''))
        return (m[0] if len(parts)>1 else m[-1]) if m else ''
    line=next((l for l in tail.strip().split('\n') if l.strip()),'')
    return norm(line.replace(',',' '))
def correct(text,target):
    a=extract(text,target); b=norm(target)
    if re.fullmatch(r'[\[\](){}<> ]+',target.strip()): return a.replace(' ','')==b.replace(' ','')
    return a==b
