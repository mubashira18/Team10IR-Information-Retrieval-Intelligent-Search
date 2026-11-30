"""
Preprocessing experiment used for report sections G.1 and G.2.
Runs 15 test queries (3 per BBC category) under different preprocessing
settings and prints vocabulary size, P@5, P@10, MAP and Boolean AND misses.
A document counts as relevant when its category matches the query's category.

Run from the app folder:  python experiments/run_preprocessing_experiment.py
"""
import os, sys, time, statistics as stx
APP = sys.argv[1] if len(sys.argv) > 1 else os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, APP); import ir_core as ir
docs,_ = ir.load_folder(os.path.join(APP, "dataset"))
cat = lambda n: next(c for c in ["business","entertainment","politics","sport","tech"] if c in n)
cats=[cat(d["name"]) for d in docs]
Q = {"business":["company profits and shares","oil prices rising","economic growth forecasts"],
 "entertainment":["film awards ceremony","singer released new album","box office movies"],
 "politics":["general election campaign","labour party leader","government plans for taxes"],
 "sport":["football matches won","england rugby players","tennis champion injured"],
 "tech":["mobile phones technology","computer software users","online games and internet"]}
P=ir.PreprocOptions
cfgs = {"Baseline (tokenize only)":P(False,"keep",False,"none"),
 "+ lowercase":P(True,"keep",False,"none"),
 "+ hyphen split":P(True,"split",False,"none"),
 "+ stop words":P(True,"split",True,"none"),
 "+ stemming":P(True,"split",True,"stem"),
 "+ lemmatization":P(True,"split",True,"lemma"),
 "hyphen merge (with stop words)":P(True,"merge",True,"none"),
 "hyphen keep (with stop words)":P(True,"keep",True,"none")}
def ap(ranked, rel, R):
    hits=0; s=0
    for i,d in enumerate(ranked,1):
        if cats[d]==rel: hits+=1; s+=hits/i
    return s/R
res={}
for name,o in cfgs.items():
    t0=time.perf_counter(); toks={i:ir.preprocess(d["text"],o) for i,d in enumerate(docs)}; idx=ir.InvertedIndex(toks); bt=time.perf_counter()-t0
    p5=[];p10=[];aps=[];andhits=[];orhits=[];per={}
    for c,qs in Q.items():
        for q in qs:
            qt=ir.preprocess(q,o); r=[d for d,_ in ir.search_tfidf(idx,qt,60)]
            p5.append(sum(cats[d]==c for d in r[:5])/5); p10.append(sum(cats[d]==c for d in r[:10])/10)
            aps.append(ap(r,c,12)); andhits.append(len(ir.search_boolean(idx,qt,"AND"))); per[q]=(qt,round(aps[-1],3),len(r))
    res[name]=per
    print(f"{name:32s} vocab={idx.vocab_size:5d} tokens={sum(idx.doc_len.values()):6d} P@5={stx.mean(p5):.3f} P@10={stx.mean(p10):.3f} MAP={stx.mean(aps):.3f} AND-avg={stx.mean(andhits):.2f} AND-zero={sum(h==0 for h in andhits)} build={bt:.2f}s")
print()
for q in res["+ stop words"]:
    print(f"{q:30s}", *(f"{res[k][q][1]:.3f}" for k in ["Baseline (tokenize only)","+ stop words","+ stemming","+ lemmatization"]), res["+ stemming"][q][0], res["+ lemmatization"][q][0])
# conflation examples
o_s=P(True,"split",True,"stem"); o_l=P(True,"split",True,"lemma"); o_n=P(True,"split",True,"none")
words=set(t for d in docs for t in ir.preprocess(d["text"],o_n))
from collections import defaultdict
bs=defaultdict(set); bl=defaultdict(set)
for w in words: bs[ir._stem(w)].add(w); bl[ir._lemma(w)].add(w)
print("stem groups", sum(len(v)>1 for v in bs.values()), "lemma groups", sum(len(v)>1 for v in bl.values()))
for w in ["elections","election","elected","electing","universities","university","universe","general","generation","organisation","organs","business","busy","news","new","shares","share","sharing","played","playing","players","ran","running","companies","better","went","games","gaming","markets","marketing","police","policy","policies","communication","community"]:
    if w in words: print(w, "stem:",ir._stem(w),"lemma:",ir._lemma(w))
import itertools
odd=[(s,sorted(v)) for s,v in bs.items() if len(v)>2][:0]
for s in ["gener","organ","univers","commun","polic","new","busi","market","game","play","share"]:
    if s in bs: print("stem group",s,sorted(bs[s])[:10])
