"""VerbNet 3 reader: classes, members, thematic roles and syntactic frames, reduced to
slot -> role tables per class ("subj", "obj", "iobj", "pp:to", ...).

Cached as models/vn.json so runtime never touches the zip."""
import json
import os
import re
import zipfile
import xml.etree.ElementTree as ET

ZIP = "/srv/ai/datasets/nlp/nltk/verbnet3.zip"
CACHE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "models", "vn.json")
# prepositions for VerbNet's semantic preposition restrictions
PREPSETS = {
    "src": ["from", "out of", "off", "off of", "out"],
    "dest": ["to", "into", "onto", "toward", "towards", "in", "on", "at", "inside", "under", "over", "up", "down"],
    "dest_conf": ["into", "onto", "to"],
    "dest_dir": ["to", "toward", "towards", "into", "onto"],
    "dir": ["across", "along", "around", "down", "over", "past", "through", "up", "into", "onto", "to", "toward", "towards"],
    "loc": ["in", "on", "at", "under", "over", "above", "below", "beside", "behind", "near", "inside", "outside", "between", "among", "across", "around", "against", "along", "by", "next to", "in front of"],
    "spatial": ["in", "on", "at", "under", "over", "above", "below", "beside", "behind", "near", "inside", "into", "onto", "to", "from", "through", "across", "along", "around"],
    "path": ["across", "along", "around", "down", "over", "past", "through", "up", "via"],
}


def _frames(cls_el, roles):
    frames = []
    for fr in cls_el.findall("./FRAMES/FRAME"):
        desc = fr.find("DESCRIPTION").get("primary", "")
        syn = list(fr.find("SYNTAX"))
        slots = []
        seen_verb = False
        npn = 0
        i = 0
        while i < len(syn):
            el = syn[i]
            if el.tag == "VERB":
                seen_verb = True
            elif el.tag == "NP":
                role = el.get("value")
                if not seen_verb:
                    slots.append(("subj", role))
                else:
                    npn += 1
                    slots.append(("np%d" % npn, role))
            elif el.tag == "PREP" and i + 1 < len(syn) and syn[i + 1].tag == "NP":
                v = (el.get("value") or "").strip()
                if v:
                    preps = [p.strip().lower() for p in re.split(r"[ ]+(?=[a-z])", v) if p.strip()]
                    # values like "to towards" -> each word; keep multiword ones like "out of"
                    if len(v.split()) > 1 and v in ("out of", "off of", "next to", "in front of"):
                        preps = [v]
                    else:
                        preps = v.split()
                else:
                    preps = []
                    for sr in el.iter("SELRESTR"):
                        if sr.get("Value") == "+":
                            preps += PREPSETS.get(sr.get("type"), [])
                slots.append(("pp", syn[i + 1].get("value"), sorted(set(preps))))
                i += 1
            i += 1
        # post-verb NPs: one -> obj; two -> iobj obj
        nps = [s for s in slots if s[0].startswith("np")]
        out = []
        for s in slots:
            if s[0] == "subj":
                out.append(["subj", s[1]])
            elif s[0].startswith("np"):
                if len(nps) >= 2 and s is nps[0]:
                    out.append(["iobj", s[1]])
                else:
                    out.append(["obj", s[1]])
            else:
                for p in s[2] or ["*"]:
                    out.append(["pp:" + p, s[1]])
        out = [[a.replace("?", ""), (b or "").replace("?", "")] for a, b in out]
        frames.append({"desc": desc, "slots": out})
    return frames


def _walk(el, parent_roles, parent_frames, out):
    cid = el.get("ID")
    roles = dict(parent_roles)
    for r in el.findall("./THEMROLES/THEMROLE"):
        sel = [(s.get("Value"), s.get("type")) for s in r.iter("SELRESTR")]
        roles[r.get("type")] = sel
    frames = parent_frames + _frames(el, roles)
    members = [m.get("name").replace("-", " ").replace("_", " ").lower() for m in el.findall("./MEMBERS/MEMBER")]
    wnkeys = {m.get("name").replace("-", " ").replace("_", " ").lower(): (m.get("wn") or "").split()
              for m in el.findall("./MEMBERS/MEMBER")}
    out[cid] = {"members": members, "wn": wnkeys, "roles": sorted(roles), "frames": frames,
                "animate": sorted(k for k, v in roles.items() if ("+", "animate") in v or ("+", "human") in v)}
    for sub in el.findall("./SUBCLASSES/VNSUBCLASS"):
        _walk(sub, roles, frames, out)


def _build():
    z = zipfile.ZipFile(ZIP)
    classes = {}
    for name in z.namelist():
        if not name.endswith(".xml"):
            continue
        root = ET.fromstring(z.read(name))
        _walk(root, {}, [], classes)
    # WordNet sense numbers and tagged counts for the member sense keys
    wz = zipfile.ZipFile("/srv/ai/datasets/nlp/nltk/wordnet.zip")
    sense = {}
    for l in wz.read("wordnet/index.sense").decode("latin-1").splitlines():
        f = l.split()
        sense[f[0].lower()] = (int(f[2]), int(f[3]))
    lemmas = {}
    for cid, c in classes.items():
        for m in c["members"]:
            ks = [k.lstrip("?").lower() for k in c["wn"].get(m, [])]
            ranks = [sense[k + "::" if k.count(":") == 2 else k][0] for k in ks
                     if (k + "::" if k.count(":") == 2 else k) in sense]
            cnt = sum(sense[k + "::" if k.count(":") == 2 else k][1] for k in ks
                      if (k + "::" if k.count(":") == 2 else k) in sense)
            lemmas.setdefault(m, []).append([cid, min(ranks) if ranks else 99, cnt])
        del c["wn"]
    for m in lemmas:
        lemmas[m].sort(key=lambda x: (-x[2], x[1]))
    return {"classes": classes, "lemmas": lemmas}


_V = [None]


def tables():
    if _V[0] is None:
        if os.path.exists(CACHE):
            _V[0] = json.load(open(CACHE))
        else:
            _V[0] = _build()
            json.dump(_V[0], open(CACHE, "w"))
    return _V[0]


def classes_of(lemma):
    """[(class id, best WordNet sense rank, tagged count)], most frequent sense first."""
    return tables()["lemmas"].get(lemma.lower(), [])


def cls(cid):
    return tables()["classes"][cid]
