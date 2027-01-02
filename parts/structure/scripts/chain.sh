#!/bin/bash
# Full training chain for one model set: tokeniser/lemma lists, tagger, jackknifed top-3, joint beam parser.
# usage: NNSTRUCT_CORPUS=ewt NNSTRUCT_MODELS=ewt scripts/chain.sh [skip_tagger]
set -e
cd "$(dirname "$0")/.."
PY=/home/trevor/anaconda3/envs/cool/bin/python3
D=$($PY -c "from nnstruct.config import models_dir; print(models_dir())")
mkdir -p $D
$PY -c "
from nnstruct import conllu, tokenise, lemma
from nnstruct.config import corpus
tr = conllu.load(corpus(), 'train'); tokenise.learn(tr); lemma.learn(tr); print('lists learned')"
if [ "$1" != "skip_tagger" ]; then
  NNSTRUCT_TAGFV=2 $PY scripts/train_tagger.py 6 24 nojack
  $PY -c "
import json; from nnstruct.config import models_dir
p = models_dir() + '/tagger.json'; d = json.load(open(p)); d['margin'] = 40.0; json.dump(d, open(p, 'w'))"
fi
$PY scripts/jackknife_top3.py
NNSTRUCT_FSET=1 $PY scripts/train_parser.py ${EPOCHS:-10} 25 joint $D/parser 0.9 8
echo CHAIN DONE
