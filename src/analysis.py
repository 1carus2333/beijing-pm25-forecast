from project import *
from sklearn.metrics import r2_score
o=ROOT/'results'
rows=[]
groups=[]
for h in [1,3,6,12]:
    p,q=[pd.read_csv(o/f'{k}{h}.csv',index_col=0,parse_dates=True) for k in ['tab','seq']]
    assert p.index.equals(q.index) and p.index.is_unique
    p=p.join(q)
    assert p.notna().all().all()
    if h==1:
        one=p
    for m in p.columns[1:]:
        s=metrics(p.actual,p[m])
        rows.append(dict(h=h,model=m,**s,R2=r2_score(p.actual,p[m]),gain=100*(1-s['MAE']/abs(p.actual-p.Base).mean())))
        if h==1:
            for label,g in p.groupby(pd.cut(p.actual,[0,35,75,150,np.inf],right=False),observed=True):
                groups.append(dict(model=m,level=str(label),**metrics(g.actual,g[m])))
r=pd.DataFrame(rows)
g=pd.DataFrame(groups)
r.to_csv(o/'scores.csv',index=False)
g.to_csv(o/'groups.csv',index=False)
sh=pd.read_csv(o/'shap.csv',index_col=0)
imp=sh.abs().mean().sort_values()
print(r.round(3).to_string(index=False),g[g.model.isin(['Base','LSTM'])].round(2),imp.tail(6))


main=r[~r.model.isin(['A','B'])]
