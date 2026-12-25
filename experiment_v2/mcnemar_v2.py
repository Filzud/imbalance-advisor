import pandas as pd,nested_v2 as n
from scipy.stats import binomtest
c,S,F,X=n.load();y=n.labels(S,F);P=pd.read_csv("data/predictions_v2.csv").set_index("did");h=P[n.M].idxmax(axis=1)==y
ref={m:y==m for m in("class_weight","baseline","smote")};ref["IR"]=c.ir.map(lambda v:"smote" if v<9 else "smote_enn")==y;ref["smote_enn"]=y=="smote_enn"
p={};
for k,q in ref.items():
    b,d=(h&~q).sum(),(~h&q).sum();p[k]=binomtest(b,b+d,.5).pvalue;print(k,"верно у стратегии",round(q.mean(),3),"только мета",b,"только стратегия",d,"p",round(p[k],4))
m=0
for i,k in enumerate(sorted(p,key=p.get)): m=max(m,min(1,p[k]*(len(p)-i)));print("Холм",k,round(m,4))
R=n.regret(S);print("средний разрыв каждого способа",R.mean().round(4).to_dict());print("верно у мета",h.sum())
