import json, numpy as np, matplotlib
matplotlib.use('Agg'); import matplotlib.pyplot as plt
o=json.load(open('./analysis_results.json'))
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':9,'axes.edgecolor':'#666666','axes.labelcolor':'#191919','xtick.color':'#666666','ytick.color':'#666666'})
fig,(a,b)=plt.subplots(1,2,figsize=(7.2,2.9),gridspec_kw=dict(width_ratios=[1.35,1]))
h=np.arange(1,8)
series=[('Naive','Naïve','#257de0','o','-'),('ETS(A,N,A) weekly','ETS(A,N,A)','#00b894','s','-'),('ARIMA(2,0,0)','ARIMA(2,0,0)','#f2a600','^','--'),
        ('TCN','TCN','#6a4ce2','D',':'),('Hybrid ARIMA(1,0,1)-TCN','Hybrid ARIMA(1,0,1)–TCN','#f47230','v','-')]
for k,lab,c,m,ls in series:
    a.plot(h,o['perh_MAPE'][k],color=c,marker=m,ms=4.5,lw=1.6,ls=ls,label=lab)
a.set_xlabel('Forecast horizon (days)'); a.set_ylabel('MAPE (%)'); a.set_xticks(h)
a.grid(axis='y',color='#e6e6e6',lw=.6); a.set_axisbelow(True)
for s in ['top','right']: a.spines[s].set_visible(False)
a.legend(frameon=False,fontsize=7,loc='lower right'); a.set_title('(a) MAPE by horizon',fontsize=9,loc='left')
r=[x for x in o['dm'] if x['A']=='Hybrid ARIMA(1,0,1)-TCN' and x['B']=='ARIMA(1,0,1)'][0]
d=np.array([p['dMAPE'] for p in r['perh']]); lo=np.array([p['ci'][0] for p in r['perh']]); hi=np.array([p['ci'][1] for p in r['perh']])
b.axhline(0,color='#666666',lw=.8)
b.errorbar(h,d,yerr=[d-lo,hi-d],fmt='o',color='#f47230',ms=4.5,capsize=3,lw=1.2)
b.set_xlabel('Forecast horizon (days)'); b.set_ylabel('ΔMAPE (percentage points)'); b.set_xticks(h)
b.grid(axis='y',color='#e6e6e6',lw=.6); b.set_axisbelow(True)
for s in ['top','right']: b.spines[s].set_visible(False)
b.set_title('(b) Hybrid minus ARIMA(1,0,1), 95% CI',fontsize=9,loc='left')
b.text(6.5,0.004,'α = 0',ha='center',fontsize=7.5,color='#666666')
fig.tight_layout(); fig.savefig('./Fig6_horizon_MAPE.png',dpi=300)
