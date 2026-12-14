from common import *
from scipy.optimize import minimize
from scipy import stats
import json
out={}
O=test_origins
# --- ARIMA(2,0,0) with manuscript Table 4 params (fitted 2021-2024)
A200=arma_forecasts(0.692777,[0.895964,0.056966],[],O)
# --- naive baselines
NAIVE=np.stack([np.repeat(y[t],H) for t in O])
SNAIVE=np.stack([y[t+1-7:t+1] for t in O])  # y_{t+h-7}, h=1..7
MEAN7=np.stack([np.repeat(y[t-6:t+1].mean(),H) for t in O])
# --- ETS: SES and additive weekly seasonal (ETS(A,N,A)); params fitted on 2021-2024 one-step SSE
def ses_run(a,series):
    l=series[0]; L=np.empty(len(series))
    for t,v in enumerate(series):
        l=l+a*(v-l); L[t]=l
    return L
def ses_sse(p):
    a=p[0]; l=y[0]; s=0
    for v in y[1:train_end]:
        s+=(v-l)**2; l=l+a*(v-l)
    return s
r=minimize(ses_sse,[0.5],bounds=[(1e-4,1)]); a_ses=r.x[0]
L=ses_run(a_ses,y); SES=np.stack([np.repeat(L[t],H) for t in O])
def hw_states(a,g,series,m=7):
    l=series[:m].mean(); s=list(series[:m]-l); lv=np.empty(len(series)); ss=np.empty((len(series),m))
    sse=0
    for t in range(len(series)):
        if t>=m:
            f=l+s[t%m]; err=series[t]-f; sse+= err**2 if t<train_end else 0
            l_new=l+a*err; s[t%m]=s[t%m]+g*err; l=l_new
        lv[t]=l; ss[t]=s
    return lv,ss,sse
def hw_sse(p): return hw_states(p[0],p[1],y[:train_end])[2]
r2=minimize(hw_sse,[0.5,0.1],bounds=[(1e-4,1),(1e-4,1)]); a_hw,g_hw=r2.x
lv,ss,_=hw_states(a_hw,g_hw,y)
HW=np.stack([[lv[t]+ss[t][(t+h)%7] for h in range(1,H+1)] for t in O])
models={'Naive':NAIVE,'Seasonal naive (7-day)':SNAIVE,'7-day moving average':MEAN7,'SES':SES,'ETS(A,N,A) weekly':HW,
        'ARIMA(2,0,0)':A200,'ARIMA(1,0,1)':A101,'TCN':TCN,'Hybrid ARIMA(1,0,1)-TCN':HYB}
out['ets_params']=dict(ses_alpha=a_ses,hw_alpha=a_hw,hw_gamma=g_hw)
overall={k:metrics(truth,v,mase_scale) for k,v in models.items()}
perh={k:[metrics(truth[:,h],v[:,h],mase_scale) for h in range(H)] for k,v in models.items()}
out['overall']=overall; out['perh_MAPE']={k:[r['MAPE'] for r in v] for k,v in perh.items()}
out['perh_ME']={k:[r['ME'] for r in v] for k,v in perh.items()}
out['perh_RMSE']={k:[r['RMSE'] for r in v] for k,v in perh.items()}
# --- DM tests
def ape(f): return np.abs(truth-f)/truth*100
def se(f): return ((truth-f)*1e6)**2
def nw_var(d,lag):
    d=d-d.mean(); n=len(d); g0=(d*d).sum()/n; v=g0
    for k in range(1,lag+1):
        w=1-k/(lag+1); v+=2*w*(d[k:]*d[:-k]).sum()/n
    return v
def dm(d,h):
    n=len(d); v=nw_var(d,max(h-1,0)) if h>1 else ((d-d.mean())**2).mean()
    if v<=0: v=((d-d.mean())**2).mean()
    stat=d.mean()/np.sqrt(v/n)
    k=np.sqrt((n+1-2*h+h*(h-1)/n)/n); stat*=k
    p=2*stats.t.sf(abs(stat),n-1); return stat,p
def mbb_ci(d,block=14,B=5000,seed=1):
    rng=np.random.default_rng(seed); n=len(d); nb=int(np.ceil(n/block)); means=np.empty(B)
    for b in range(B):
        st=rng.integers(0,n-block+1,nb); idx=np.concatenate([np.arange(s,s+block) for s in st])[:n]; means[b]=d[idx].mean()
    return np.percentile(means,[2.5,97.5])
comps=[('Hybrid ARIMA(1,0,1)-TCN','ARIMA(1,0,1)'),('Hybrid ARIMA(1,0,1)-TCN','ARIMA(2,0,0)'),('Hybrid ARIMA(1,0,1)-TCN','TCN'),
       ('Hybrid ARIMA(1,0,1)-TCN','Naive'),('Hybrid ARIMA(1,0,1)-TCN','ETS(A,N,A) weekly'),('ARIMA(1,0,1)','ARIMA(2,0,0)')]
dmres=[]
for a,b in comps:
    row=dict(A=a,B=b)
    da=ape(models[a])-ape(models[b])  # negative favours A
    dq=se(models[a])-se(models[b])
    pooled=da.mean(axis=1); pooled_q=dq.mean(axis=1)
    # pooled: average over horizons per origin, HAC lag 6 (overlap), plain DM w/o HLN
    n=len(pooled); v=nw_var(pooled,6); s=pooled.mean()/np.sqrt(v/n); row['pooled_dMAPE']=pooled.mean(); row['pooled_DM_APE']=s; row['pooled_p_APE']=2*stats.t.sf(abs(s),n-1)
    v=nw_var(pooled_q,6); s=pooled_q.mean()/np.sqrt(v/n); row['pooled_DM_SE']=s; row['pooled_p_SE']=2*stats.t.sf(abs(s),n-1)
    row['ci_dMAPE_b14']=mbb_ci(pooled).tolist(); row['ci_dMAPE_b28']=mbb_ci(pooled,28).tolist()
    row['perh']=[dict(h=h+1,dMAPE=da[:,h].mean(),DM=dm(da[:,h],h+1)[0],p=dm(da[:,h],h+1)[1],ci=mbb_ci(da[:,h],14,2000).tolist()) for h in range(H)]
    dmres.append(row)
out['dm']=dmres
# --- peak demand: target >= 90th percentile of training data (threshold from 2021-2024)
thr=np.quantile(y[:train_end],0.9); mask=truth>=thr
out['peak_thr']=thr*1e6; out['peak_n']=int(mask.sum()); out['peak_days']=int((y[train_end:]>=thr).sum())
out['peak']={k:dict(MAPE=(np.abs(truth-v)/truth)[mask].mean()*100, ME=((truth-v)[mask]).mean()*1e6, MAE=np.abs(truth-v)[mask].mean()*1e6) for k,v in models.items()}
# --- PI for ARIMA(1,0,1): psi weights
phi,th,s2=0.955642,-0.059693,0.000125
psi=[1]+[phi**(j-1)*(phi+th) for j in range(1,H)]
sd=np.sqrt(s2*np.cumsum(np.square(psi)))
cov={}
for nm,f in [('ARIMA(1,0,1)',A101),('Hybrid ARIMA(1,0,1)-TCN',HYB)]:
    lo=f-1.96*sd; hi=f+1.96*sd; inside=(truth>=lo)&(truth<=hi)
    cov[nm]=dict(per_h=(inside.mean(axis=0)*100).tolist(),overall=inside.mean()*100)
out['pi_sd_m3']=(sd*1e6).tolist(); out['pi_width_m3']=(2*1.96*sd*1e6).tolist(); out['pi_cov']=cov
# --- shrinkage sensitivity (raw alpha recovered from frozen weights; clipping did not bind)
raw=alpha/(55/105)
sens={}
for k in [0,25,50,100,200]:
    al=np.clip(raw,0,1.3)*55/(55+k); f=A101+al[None,:]*CORR
    sens[k]=dict(alpha=al.tolist(),MAPE=(np.abs(truth-f)/truth).mean()*100)
f=A101+CORR; sens['unweighted (alpha=1)']=dict(MAPE=(np.abs(truth-f)/truth).mean()*100, perh=((np.abs(truth-f)/truth).mean(axis=0)*100).tolist())
out['shrink']=sens
# --- day-of-week / acf
z=y[:train_end]-y[:train_end].mean()
out['acf']={l:float((z[l:]*z[:-l]).sum()/(z*z).sum()) for l in [1,2,7,14,365]}
# --- quarterly MAPE to examine stability
q=pd.to_datetime(res.tanggal_target).dt.quarter.to_numpy().reshape(-1,H)
out['quarter']={k:{int(qq):float((np.abs(truth-v)/truth)[q==qq].mean()*100) for qq in [1,2,3,4]} for k,v in models.items() if k in ['ARIMA(1,0,1)','TCN','Hybrid ARIMA(1,0,1)-TCN','Naive','ETS(A,N,A) weekly']}
# --- residual analysis of ARIMA(1,0,1) test errors: Ljung-Box on 1-step errors 2025, BDS-like? use LB on errors and on squared errors
e1=(truth[:,0]-A101[:,0])
def lb(x,lags):
    x=x-x.mean(); n=len(x); r=[(x[k:]*x[:-k]).sum()/(x*x).sum() for k in range(1,max(lags)+1)]
    return {L:(n*(n+2)*sum(r[k-1]**2/(n-k) for k in range(1,L+1)), stats.chi2.sf(n*(n+2)*sum(r[k-1]**2/(n-k) for k in range(1,L+1)),L)) for L in lags}
out['lb_test_e1']=lb(e1,[7,14,21]); out['lb_test_e1_sq']=lb(e1**2,[7,14,21])
out['dow_mean_train']=pd.Series(y[:train_end]*1e6).groupby(dates[:train_end].dt.dayofweek.to_numpy()).mean().round(0).tolist()
json.dump(out,open('./analysis_results.json','w'),indent=1,default=float)
np.savez('./forecasts_extra.npz',A200=A200,NAIVE=NAIVE,SNAIVE=SNAIVE,MEAN7=MEAN7,SES=SES,HW=HW)
