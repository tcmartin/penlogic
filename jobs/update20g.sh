#!/bin/bash
# Detached job: train the tables on 14.4 GB more Wikipedia, then score the fresh set.
cd /home/trevor/Projects/Research/nonneural-lm
D=/srv/ai/projects/nonneural-lm-data/enwiki
cp /srv/ai/projects/nonneural-lm-data/tables_wiki6g.bin /srv/ai/projects/nonneural-lm-data/tables_wiki20g.bin
/usr/bin/time -v nice -n 5 ngram/target/release/hashlm update /srv/ai/projects/nonneural-lm-data/tables_wiki20g.bin 25 $D/more0.txt $D/more1.txt $D/more2.txt $D/more3.txt $D/more4.txt $D/more5.txt $D/more6.txt $D/more7.txt 2>&1 | grep -E "built|Elapsed|Maximum res"
O="d1=0.75 d2=0.9 d3=0.97 maxk=64 lr=0.006"
ngram/target/release/bytes3 data/wikitext103/train.txt /srv/ai/projects/nonneural-lm-data/tables_wiki20g.bin data/wikitext103/validation.txt data/fresh/wiki-2026-12.txt results/v5_fresh_bits.f32 $O 2>&1 | grep -E "warmup 1|solo" | tail -2
echo DONE
