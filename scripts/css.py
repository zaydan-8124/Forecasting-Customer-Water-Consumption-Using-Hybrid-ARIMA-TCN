from common import *
from scipy.optimize import minimize
def css_fit(series,p,q):
    def nll(par):
        mu=par[0]; ph=par[1:1+p]; th=par[1+p:]
        z=series-mu; e=np.zeros(len(z)); 
        for t in range(len(z)):
            ar=sum(ph[i]*z[t-1-i] for i in range(p) if t-1-i>=0); ma=sum(th[j]*e[t-1-j] for j in range(q) if t-1-j>=0)
            e[t]=z[t]-ar-ma
        return (e[max(p,1):]**2).sum()
    x0=[series.mean()]+[0.5]+[0.1]*(p-1)+[0.0]*q
    r=minimize(nll,x0,method='Nelder-Mead',options=dict(maxiter=4000,xatol=1e-8,fatol=1e-12))
    n=len(series)-max(p,1); return r.x, r.fun/n
if __name__=='__main__':
    for (p,q) in [(1,1),(2,0)]:
        par,s2=css_fit(y[:train_end],p,q); print('2021-2024',p,q,par.round(6),s2)
