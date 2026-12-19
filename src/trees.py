from project import *
import xgboost as xgb
import joblib

out=ROOT/'results'
out.mkdir(exist_ok=True)
d=load_data(DEFAULT_DATA)
trials=[]
for h in [1,3,6,12]:
    X,y,times=make_features(d,horizon=h)
    t=pd.DatetimeIndex(times)
    ok=y.notna() & X.pm_lag_0.notna()
    a,b,c=[ok & mask for mask in [t.year<=2012,t.year==2013,t.year==2014]]
    P=pd.DataFrame({'actual':y[c].values,'Base':X.loc[c,'pm_lag_0'].values},index=t[c])
    P.index.name='time'
    for name in (['XGB','Ridge','RF','A','B'] if h==1 else ['XGB']):
        z=X.drop(columns=WEATHER) if name=='B' else X.drop(columns=X.filter(regex='^pm_').columns) if name=='A' else X
        z=pd.get_dummies(z,columns=['cbwd'] if 'cbwd' in z else [],dtype=float)
        best=np.inf
        for v in ([1,10,100] if name=='Ridge' else [12,None] if name=='RF' else [3,6]):
            if name=='Ridge':
                m=build_model('ridge',z.columns,dict(alpha=v))
            elif name=='RF':
                m=build_model('rf',z.columns,dict(n_estimators=200,max_depth=v,min_samples_leaf=3))
                m.set_params(model__n_jobs=8)
            else:
                m=xgb.XGBRegressor(n_estimators=250,max_depth=v,learning_rate=.05,n_jobs=8,random_state=42)
            m.fit(z[a],y[a])
            score=metrics(y[b],m.predict(z[b]).clip(0))['MAE']
            trials.append([h,name,v,score])
            if score<best:
                best,model=score,m
        P[name]=model.predict(z[c]).clip(0)
        joblib.dump(model,out/f'{name}{h}.joblib')
        if name=='XGB' and h==1:
            sample=z[c].iloc[::5]
            shap=model.get_booster().predict(xgb.DMatrix(sample),pred_contribs=True)
            np.testing.assert_allclose(shap.sum(1),model.predict(sample),atol=.003)
            pd.DataFrame(shap[:,:-1],columns=z.columns,index=sample.index).to_csv(out/'shap.csv')
            sample.to_csv(out/'inputs.csv')
        print(h,name,best)
    P.to_csv(out/f'tab{h}.csv')
    pd.DataFrame(trials,columns=['h','model','param','MAE']).to_csv(out/'validation.csv',index=False)
