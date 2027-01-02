"""Dump the titles of the current index (articles.bin points into the text shards) to a text file."""
import mmap, struct, sys
d = sys.argv[1]
shards = [l.strip() for l in open(f"{d}/shards.txt")]
fhs = [open(s, "rb") for s in shards]
mm = [mmap.mmap(f.fileno(), 0, access=mmap.ACCESS_READ) for f in fhs]
a = open(f"{d}/articles.bin", "rb").read()
n = len(a) // 16 - 1
out = open(sys.argv[2], "w", encoding="utf8")
for i in range(n):
    off, tl, fp = struct.unpack_from("<QII", a, i * 16)
    s, o = off >> 40, off & ((1 << 40) - 1)
    out.write(mm[s][o:o + tl].decode("utf8", "replace") + "\n")
out.close()
print(n)
