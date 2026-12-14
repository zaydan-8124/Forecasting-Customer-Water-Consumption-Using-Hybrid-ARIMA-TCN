from common import *
from css import css_fit
import json
s22=int(np.where(dates==pd.Timestamp('2022-01-01'))[0][0])
out={}
for (p,q) in [(1,1),(2,0)]:
    for lab,start in [('2021-2024',0),('2022-2024',s22)]:
        par,s2=css_fit(y[start:train_end],p,q)
        mu=par[0]; ph=list(par[1:1+p]); th=list(par[1+p:])
        # forecasts using fixed params; recursion started at 'start'
        z=y-mu; e=np.zeros(len(y))
        for t in range(start,len(y)):
            ar=sum(ph[i]*z[t-1-i] for i in range(p) if t-1-i>=start); ma=sum(th[j]*e[t-1-j] for j in range(q) if t-1-j>=start)
            e[t]=z[t]-ar-ma
        F=[]
        for t in test_origins:
            zz=list(z[:t+1]); ee=list(e[:t+1]); f=[]
            for k in range(H):
                v=sum(ph[i]*zz[-1-i] for i in range(p))+sum(th[j]*ee[-1-j] for j in range(q)); zz.append(v); ee.append(0); f.append(v+mu)
            F.append(f)
        F=np.array(F); ape=np.abs(truth-F)/truth*100
        out[f'ARIMA({p},0,{q}) {lab}']=dict(params=par.tolist(),MAPE=ape.mean(),perh=ape.mean(0).tolist(),RMSE=np.sqrt((((truth-F)*1e6)**2).mean()))
for k,v in out.items(): print(k,[round(x,6) for x in v['params']],round(v['MAPE'],4),[round(x,4) for x in v['perh']],round(v['RMSE'],1))
json.dump(out,open('./sens2022.json','w'),indent=1)
