import numpy as np, pandas as pd
D='./'
df=pd.read_excel(D+'Volume_Pemakaian_Air_Harian_2021-2025.xlsx'); df.columns=['date','y']
dates=pd.to_datetime(df.date); y=df.y.to_numpy(float)/1e6
H=7
train_end=int(np.where(dates==pd.Timestamp('2024-12-31'))[0][0])+1
res=pd.read_csv(D+'Optimasi_Hybrid_ARIMA_TCN_Hasil_2025.csv')
test_origins=np.arange(train_end-1,len(y)-H)
def mat(col): return res[col].to_numpy().reshape(-1,H)/1e6
truth=mat('target_m3'); A101=mat('ARIMA_m3'); TCN=mat('TCN_m3'); HYB=mat('prediksi_hybrid_m3'); CORR=mat('koreksi_TCN_mentah_m3')
alpha=res.bobot_koreksi_validasi.to_numpy()[:H]
assert np.allclose(truth,np.stack([y[t+1:t+H+1] for t in test_origins]))

def arma_forecasts(c,phis,thetas,origins,h=H):
    """Fixed-parameter ARMA with constant mean c; innovations by recursion from start."""
    p,q=len(phis),len(thetas); mu=c
    z=y-mu; e=np.zeros(len(y))
    for t in range(len(y)):
        ar=sum(phis[i]*z[t-1-i] for i in range(p) if t-1-i>=0)
        ma=sum(thetas[j]*e[t-1-j] for j in range(q) if t-1-j>=0)
        e[t]=z[t]-ar-ma
    out=[]
    for t in origins:
        zz=list(z[:t+1]); ee=list(e[:t+1]); f=[]
        for k in range(h):
            ar=sum(phis[i]*zz[-1-i] for i in range(p))
            ma=sum(thetas[j]*ee[-1-j] for j in range(q))
            zz.append(ar+ma); ee.append(0.0); f.append(ar+ma+mu)
        out.append(f)
    return np.array(out)

def metrics(a,p,scale):
    a=np.asarray(a)*1e6;p=np.asarray(p)*1e6;err=a-p
    return dict(MAE=np.abs(err).mean(),RMSE=np.sqrt((err**2).mean()),ME=err.mean(),MAPE=(np.abs(err)/a).mean()*100,MASE=np.abs(err).mean()/scale)
# MASE scale: in-sample one-step naive MAE on 2021-2024 (m3)
mase_scale=np.abs(np.diff(y[:train_end])).mean()*1e6
