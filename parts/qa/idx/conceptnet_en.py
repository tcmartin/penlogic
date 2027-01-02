"""English-English ConceptNet 5 edges (untrusted parquet; read with python3 -I) -> TSV: rel, a, b, weight.
Concepts are reduced to their surface text ('/c/en/ice_cream/n' -> 'ice cream')."""
import glob, sys
import pyarrow.parquet as pq
import pyarrow.compute as pc

KEEP = {"/r/Synonym", "/r/IsA", "/r/RelatedTo", "/r/FormOf", "/r/DerivedFrom", "/r/SimilarTo", "/r/PartOf",
        "/r/HasA", "/r/UsedFor", "/r/CapableOf", "/r/AtLocation", "/r/HasProperty", "/r/MadeOf", "/r/Antonym",
        "/r/DefinedAs", "/r/MannerOf", "/r/HasContext", "/r/EtymologicallyRelatedTo", "/r/Causes", "/r/HasPrerequisite"}
out = open(sys.argv[2], "w", encoding="utf8")
n = 0
for f in sorted(glob.glob(sys.argv[1] + "/*.parquet")):
    t = pq.read_table(f, columns=["rel", "arg1", "arg2", "weight"])
    m = pc.and_(pc.starts_with(t["arg1"], "/c/en/"), pc.starts_with(t["arg2"], "/c/en/"))
    t = t.filter(m)
    for rel, a, b, w in zip(t["rel"].to_pylist(), t["arg1"].to_pylist(), t["arg2"].to_pylist(), t["weight"].to_pylist()):
        if rel not in KEEP:
            continue
        a = a.split("/")[3].replace("_", " ")
        b = b.split("/")[3].replace("_", " ")
        if a == b or "\t" in a or "\t" in b:
            continue
        out.write(f"{rel[3:]}\t{a}\t{b}\t{w:.3f}\n")
        n += 1
    print(f, n, flush=True)
out.close()
print("edges", n)
