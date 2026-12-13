"""Check every raise and the action-type score with the pinned Halo code and saved answers.
python raises.py /path/to/halo
"""
from pathlib import Path
import sys,math
sys.path.insert(0,str(Path(sys.argv[1]).resolve()/'the_tell'/'scripts'))
import eval_bounded as e
data=e.prepare()
replies=e.h.read(e.RESULTS/'512'/'answers.jsonl')
for seed in [42,43,44]:
    rows=[r for r in replies if r['seed']==seed and r['arm']=='trained']
    assert len(rows)==len(data)==72
    hits=optimal=raises=good_raises=0
    for i,(p,r) in enumerate(zip(data,rows,strict=True),1):
        x=e.score(p,r,512)
        assert x['legal']
        hits+=int(x['correct'])
        v=p['values']
        best=math.isclose(x['value'],max(v.values()),abs_tol=1e-9)
        optimal+=int(best)
        if x['move']!='CALL':
            raises+=1
            good_raises+=int(best)
            print(seed,i,x['move'],round(x['value'],5),round(v['CALL'],5),round(max(v.values()),5))
    assert (hits,optimal,raises,good_raises)==(50,49,14,13)
    print(seed, 'correct action types',hits,'of 72. Best-valued moves',optimal,'of 72. Best-valued raises',good_raises,'of',raises)
