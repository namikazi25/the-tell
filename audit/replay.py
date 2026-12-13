"""Post hoc label check. Run python replay.py /path/to/halo [final.jsonl] with Python 3.11+ and NumPy.
Use namikazi25/halo at 43a56a23cb5cc5518d357c2bbadaaf438cfea68e. No model or network required.
"""
from collections import Counter,defaultdict
import hashlib,json,math,sys
from pathlib import Path
import numpy as np
sys.path.insert(0,str(Path(sys.argv[1]).resolve()/'the_tell'/'scripts'))
import eval_history as h
from tell.odds import prob_true
file=Path(sys.argv[2]) if len(sys.argv)>2 else Path(__file__).with_name('final.jsonl')
records=h.read(file)
assert len({r['seed'] for r in records})==len(records)
rows=[]; kinds=Counter(); prompts=set()
for r in records:
    g=h.LiarsDice(r['seed'])
    bot=h.make_bot(r['opponent'],r['seed']+101)
    for b in r['history']:
        m=h.parse(b)
        if g.turn!=r['seat']:assert bot.move(g,g.turn)==m
        g.apply(m)
    assert g.turn==r['seat'] and list(g.hands[g.turn])==r['hand'] and len(r['actions'])==8
    hand=g.hands[g.turn]
    key=(hand,tuple(r['history']))
    prompts.add(key)
    beliefs=[h.marginalized_opponent_posterior(hand,g.history,g.turn,h.BOTS,w)
             for w in [h.PRIOR,(.2,)*5,(.4,.15,.25,.15,.05)]]
    assert any(tuple(o)==g.hands[1-g.turn] and b==r['opponent'] for b,o,_ in beliefs[0])
    for i,s in enumerate(r['actions']):
        if s in ['TIMEOUT','INVALID','CALL']:
            kinds[s]+=1
            if s=='CALL':assert g.is_legal(h.parse(s))
            continue
        m=h.parse(s)
        assert g.is_legal(m)
        kinds['BID']+=1
        prior=prob_true(m,hand)
        probs=[math.fsum(w for _,other,w in d if hand.count(m.face)+other.count(m.face)>=m.quantity) for d in beliefs]
        rows.append((key,s,prior,probs,g.count(m.face)>=m.quantity,r['seed'],i))
def tab(rows,j=0):
    cells=Counter()
    for k,s,p,ps,t,seed,i in rows:
        a='flagged' if p<.5 else 'unflagged'
        b='unlikely' if ps[j]<.5-1e-12 else 'likely'
        cells[a+'_'+b]+=1
    return dict(cells)
def truth(rows):
    return dict(Counter(('unlikely' if ps[0]<.5-1e-12 else 'likely')+('_true' if t else '_false')
                        for k,s,p,ps,t,seed,i in rows if p<.5))
def interval(rows):
    # Bootstrap visible prompts, keeping all candidate bids for each prompt together.
    groups=defaultdict(lambda:[0,0])
    for k,s,p,ps,t,seed,i in rows:
        if p<.5:
            groups[k][0]+=int(ps[0]>=.5-1e-12)
            groups[k][1]+=1
    a=np.asarray(list(groups.values()))
    rng=np.random.default_rng(20261213)
    parts=[a[rng.integers(0,len(a),size=(100,len(a)))].sum(axis=1) for _ in range(100)]
    x,y=np.concatenate(parts).T
    return [round(float(z),5) for z in np.quantile(x/y,[.025,.975])]
unique=list({(x[0],x[1]):x for x in rows}.values())
deals=list({(x[5],x[1]):x for x in rows}.values())
print(json.dumps(dict(sha256=hashlib.sha256(file.read_bytes()).hexdigest(),positions=len(records),prompts=len(prompts),
  actions=kinds,all_samples=tab(rows),truth_samples=truth(rows),interval_samples=interval(rows),
  distinct=tab(unique),interval_distinct=interval(unique),truth_per_deal_bid=truth(deals),
  sample_one=tab([x for x in rows if x[6]==0]),distinct_equal_weights=tab(unique,1),distinct_schedule_weights=tab(unique,2),
  flagged_prompts=len({x[0] for x in unique if x[2]<.5}),changed_prompts=len({x[0] for x in unique if x[2]<.5 and x[3][0]>=.5-1e-12})),indent=2))
