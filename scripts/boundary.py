from common import *
import json
d=np.load('./forecasts_extra.npz')
o=pd.to_datetime(res.tanggal_origin).dt.month.to_numpy().reshape(-1,H); t=pd.to_datetime(res.tanggal_target).dt.month.to_numpy().reshape(-1,H)
cross=o!=t
models={'Naive':d['NAIVE'],'ETS(A,N,A) weekly':d['HW'],'ARIMA(2,0,0)':d['A200'],'ARIMA(1,0,1)':A101,'TCN':TCN,'Hybrid ARIMA(1,0,1)-TCN':HYB}
out={'share_pairs_cross':float(cross.mean())}
for k,v in models.items():
    ape=np.abs(truth-v)/truth*100; se=((truth-v)*1e6)**2
    out[k]=dict(MAPE_within=float(ape[~cross].mean()),MAPE_cross=float(ape[cross].mean()),share_abs_err_cross=float((ape[cross].sum())/ape.sum()),share_se_cross=float(se[cross].sum()/se.sum()))
print(json.dumps(out,indent=1)); json.dump(out,open('./boundary.json','w'),indent=1)
