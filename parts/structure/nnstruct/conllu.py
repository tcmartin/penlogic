"""Read and write CoNLL-U. Multi-word token lines are kept (for the surface text);
empty nodes (ids like 8.1) are dropped."""
import os

UD = "/srv/ai/datasets/nlp/ud"
FILES = {
    "ewt": os.path.join(UD, "UD_English-EWT", "en_ewt-ud-{}.conllu"),
    "gum": os.path.join(UD, "UD_English-GUM", "en_gum-ud-{}.conllu"),
}


class Sent:
    __slots__ = ("id", "text", "form", "lemma", "upos", "xpos", "feats", "head", "deprel", "misc", "mwt", "meta")

    def __init__(self):
        self.id = ""; self.text = ""; self.meta = []
        self.form, self.lemma, self.upos, self.xpos, self.feats = [], [], [], [], []
        self.head, self.deprel, self.misc = [], [], []
        self.mwt = []   # (first, last, surface, misc), 1-based word indices

    def __len__(self):
        return len(self.form)


def read(path):
    out, s = [], Sent()
    with open(path, encoding="utf-8") as fh:
        for line in fh:
            line = line.rstrip("\n")
            if not line:
                if s.form:
                    out.append(s)
                s = Sent()
                continue
            if line.startswith("#"):
                s.meta.append(line)
                if line.startswith("# sent_id = "):
                    s.id = line[12:]
                elif line.startswith("# text = "):
                    s.text = line[9:]
                continue
            c = line.split("\t")
            if "." in c[0]:
                continue
            if "-" in c[0]:
                a, b = c[0].split("-")
                s.mwt.append((int(a), int(b), c[1], c[9]))
                continue
            s.form.append(c[1]); s.lemma.append(c[2]); s.upos.append(c[3]); s.xpos.append(c[4])
            s.feats.append(c[5]); s.head.append(int(c[6])); s.deprel.append(c[7]); s.misc.append(c[9])
    if s.form:
        out.append(s)
    return out


def load(corpus, split):
    if corpus == "both":
        return load("ewt", split) + load("gum", split)
    if split == "test" and os.environ.get("NNSTRUCT_TEST") != "1":
        raise RuntimeError("UD test files are held out: set NNSTRUCT_TEST=1 only at a frozen tag")
    return read(FILES[corpus].format(split))


def write(sents, path):
    with open(path, "w", encoding="utf-8") as fh:
        for s in sents:
            if s.id:
                fh.write("# sent_id = %s\n" % s.id)
            if s.text:
                fh.write("# text = %s\n" % s.text)
            mw = {a: (a, b, surf, misc) for a, b, surf, misc in s.mwt}
            for i in range(len(s)):
                if i + 1 in mw:
                    a, b, surf, misc = mw[i + 1]
                    fh.write("%d-%d\t%s\t_\t_\t_\t_\t_\t_\t_\t%s\n" % (a, b, surf, misc or "_"))
                fh.write("\t".join([str(i + 1), s.form[i], s.lemma[i] or "_", s.upos[i] or "_", s.xpos[i] or "_",
                                    s.feats[i] or "_", str(s.head[i]), s.deprel[i] or "_", "_", s.misc[i] or "_"]) + "\n")
            fh.write("\n")
