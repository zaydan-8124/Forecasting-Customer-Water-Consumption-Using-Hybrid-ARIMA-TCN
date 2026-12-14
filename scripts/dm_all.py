from common import *
import json
from scipy import stats
exec(open('analysis.py').read().split('# --- DM tests')[0].split("out={}")[1].replace('json.dump','#'), globals()) if False else None
d=np.load('./forecasts_extra.npz')
models={'Naive':d['NAIVE'],'Seasonal naive (7-day)':d['SNAIVE'],'7-day moving average':d['MEAN7'],'SES':d['SES'],'ETS(A,N,A) weekly':d['HW'],'ARIMA(2,0,0)':d['A200'],'ARIMA(1,0,1)':A101,'TCN':TCN}
def nw(dd,lag):
    dd=dd-dd.mean(); n=len(dd); v=(dd*dd).sum()/n
    for k in range(1,lag+1): v+=2*(1-k/(lag+1))*(dd[k:]*dd[:-k]).sum()/n
    return v
out={}
for k,v in models.items():
    a=(np.abs(truth-HYB)/truth - np.abs(truth-v)/truth).mean(1)*100
    q=(((truth-HYB)*1e6)**2-((truth-v)*1e6)**2).mean(1)
    r={}
    for nm,x in [('APE',a),('SE',q)]:
        s=x.mean()/np.sqrt(nw(x,6)/len(x)); r[nm]=(float(s),float(2*stats.t.sf(abs(s),len(x)-1)))
    out[k]=r; print(k,r)
json.dump(out,open('./dm_all.json','w'))
