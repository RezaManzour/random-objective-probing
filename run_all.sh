#!/bin/sh
# Regenerates every raw result (about 25 minutes of CPU time for the main part, plus the 60 s limits of the benchmark part).
cd "$(dirname "$0")/src" || exit 1
for f in JSP FJSP RCPSP JSPWT SDST; do for s in 0 1 2; do for a in 0 10 20; do echo "$f $s $a $((a+10))"; done; done; done | xargs -P4 -L1 python run.py
for i in ft06 la01 la02 la03 la04 la05 la06 la07 la08 la09 la10; do echo $i; done | xargs -P4 -L1 python bench.py
python equiv.py; python more.py
python weights.py; python large.py; python published.py
