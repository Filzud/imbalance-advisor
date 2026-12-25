import numpy as np,pandas as pd,nested_v2 as n
c,S,F,X=n.load();y,R=n.labels(S,F),n.regret(S);P=pd.read_csv("data/predictions_v2.csv").set_index("did");pred=P[n.M].idxmax(axis=1)
r=pd.Series([R.at[d,pred[d]] for d in c.index],c.index);band=pd.cut(c.ir,[0,3,9,1e9],right=False,labels=["лёгкий","средний","тяжёлый"])
T=pd.DataFrame({"r":r,"hit":pred==y,"cw":R.class_weight,"base":R.baseline,"smote":R.smote,"b":band});print(T.groupby("b",observed=True).agg(n=("r","size"),hit=("hit","mean"),r=("r","mean"),med=("r","median"),cw=("cw","mean"),base=("base","mean"),smote=("smote","mean")).round(4))
print("нулевой",(r<1e-12).sum(),"<=.02",(r<=.02).mean().round(3),">.1",(r>.1).sum(),"проц",np.percentile(r,[75,90]).round(3))
print(pd.crosstab(y,pred))
top=r.nlargest(6);print(pd.DataFrame({"n":c.name[top.index],"r":top,"y":y[top.index],"p":pred[top.index],"cw":R.class_weight[top.index]}))
# устойчивость метки между повторами
# равенство внутри повтора разрешается так же, как в разметке: F1, затем порядок списка
a=[]
for d in c.index:
    t=pd.read_csv(f"data/per_dataset/{d}_label.csv").groupby(["repeat","method"])[["pr_auc","f1"]].mean()
    p1,f1=(t[k].unstack()[n.M] for k in ("pr_auc","f1"))
    a.append((n.labels(p1,f1)==y[d]).mean())
print("метка повторяется в отдельном повторе",np.mean(a).round(3),"во всех 5:",(np.array(a)==1).sum())
g=S.apply(lambda v:v.nlargest(2).iloc[0]-v.nlargest(2).iloc[1],axis=1);print("разница 1-2 места <0.005:",(g<.005).mean().round(3),"медиана",g.median().round(4));print("отсутствует способ",S.isna().sum().to_dict())
