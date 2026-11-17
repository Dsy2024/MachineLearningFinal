"""Descriptive financial statistics, with date-clustered uncertainty."""
import warnings
import numpy as np
import pandas as pd
from scipy import stats
from statsmodels.tsa.stattools import acf,pacf,adfuller,kpss
from statsmodels.stats.diagnostic import acorr_ljungbox,het_arch
import statsmodels.api as sm
from src.statistical_research.core import hac_mean,mbb_mean,fdr


def known_regimes(dates,market_feature,volatility):
    """Pre-reference classifications use past-only expanding thresholds."""
    dates=pd.DatetimeIndex(dates);vol=np.asarray(volatility,float);market=np.asarray(market_feature,float)
    reference=dates<pd.Timestamp('2024-01-01')
    threshold=pd.Series(vol).expanding(min_periods=60).median().shift(1).to_numpy(copy=True)
    threshold[~reference]=np.nanmedian(vol[reference])
    direction=np.where(np.isfinite(market),np.where(market>=0,'prior_up','prior_down'),'unknown_direction')
    risk=np.where(np.isfinite(vol)&np.isfinite(threshold),np.where(vol>threshold,'high_vol','low_vol'),'unknown_vol')
    return pd.DataFrame(dict(date=dates,regime=direction+'__'+risk,regime_schema=np.where(reference,'past_expanding_median','fixed_pre2024_median'),
        known_market_feature=market,known_volatility=vol,threshold=threshold))


def stats_row(x):
    r=x.realized_return.dropna();d=x.groupby('date').realized_return.mean();h=hac_mean(d)
    lo,hi=mbb_mean(d)
    q=r.quantile([.001,.01,.05,.25,.5,.75,.95,.99,.999])
    return dict(rows=len(r),days=len(d),mean=r.mean(),median=r.median(),variance=r.var(),std=r.std(),skew=r.skew(),
        excess_kurtosis=r.kurt(),positive_ratio=r.gt(0).mean(),negative_ratio=r.lt(0).mean(),zero_ratio=r.eq(0).mean(),
        mean_daily=d.mean(),daily_mean_hac_se=h['se'],daily_mean_ci_low=lo,daily_mean_ci_high=hi,
        min=r.min(),max=r.max(),abs_over_3pct=r.abs().ge(.03).mean(),**{f'q{int(k*1000):03d}':v for k,v in q.items()})


def longest_run(values):
    a=np.asarray(values,float);good=np.isfinite(a);p=np.r_[False,good,False].astype(int);start=np.flatnonzero(np.diff(p)==1);end=np.flatnonzero(np.diff(p)==-1)
    if not len(start):return np.array([])
    k=np.argmax(end-start);return a[start[k]:end[k]]


def series_diagnostics(series,entity,period):
    s=pd.Series(series,dtype=float);v=longest_run(s)
    out=dict(entity=entity,period=period,total_valid=int(s.notna().sum()),contiguous_n=len(v),status='ok')
    if len(v)<80:return dict(**{**out,'status':'insufficient_contiguous_run'})
    a=acf(v,nlags=20,fft=True);pa=pacf(v,nlags=20,method='ywm')
    for lag in [1,2,3,5,10,20]:out[f'acf_{lag}']=float(a[lag]);out[f'pacf_{lag}']=float(pa[lag])
    # AR1 effect is estimated on the full date grid with valid adjacent pairs.
    lag=s.shift();ok=s.notna()&lag.notna()
    fit=sm.OLS(s[ok],sm.add_constant(lag[ok])).fit(cov_type='HAC',cov_kwds={'maxlags':10})
    out.update(ar1_effect=float(fit.params.iloc[1]),ar1_low=float(fit.conf_int().iloc[1,0]),ar1_high=float(fit.conf_int().iloc[1,1]),ar1_p=float(fit.pvalues.iloc[1]))
    with warnings.catch_warnings(record=True) as captured:
        warnings.simplefilter('always')
        ad=adfuller(v,maxlag=5,autolag='AIC');kp=kpss(v,regression='c',nlags='auto')
        lb=acorr_ljungbox(v,lags=[5,10,20],return_df=True)
        arch=het_arch(v-v.mean(),nlags=5)
    out.update(adf_stat=float(ad[0]),adf_p=float(ad[1]),kpss_stat=float(kp[0]),kpss_p=float(kp[1]),
        ljung_box_5_p=float(lb.loc[5,'lb_pvalue']),ljung_box_20_p=float(lb.loc[20,'lb_pvalue']),
        arch_lm=float(arch[0]),arch_p=float(arch[1]),arch_aux_r2=float(arch[0]/(len(v)-5)),
        squared_acf1=float(acf(np.square(v-v.mean()),nlags=1,fft=True)[1]),
        warnings='; '.join(str(w.message) for w in captured))
    return out


def run(data):
    root=data.root;meta=data.meta
    records=[];stocks=[];groups=[]
    for universe,ids in [('Top50',data.top50),('Top100',data.ids),('Additional50',[s for s in data.ids if s not in data.top50])]:
        x=meta.loc[meta.stock_id.isin(ids)&meta.realized_return.notna()].copy()
        records.append(dict(universe=universe,**stats_row(x)))
        for stock,q in x.groupby('stock_id'):
            if universe!='Top100':continue
            stocks.append(dict(stock_id=stock,in_top50=stock in data.top50,**stats_row(q)))
        for period,q in x.groupby(x.date.dt.year):groups.append(dict(universe=universe,frequency='year',period=str(period),**stats_row(q)))
        for period,q in x.groupby(x.date.dt.to_period('M')):groups.append(dict(universe=universe,frequency='month',period=str(period),**stats_row(q)))
    pd.DataFrame(records).to_csv(root/'target_statistics.csv',index=False);pd.DataFrame(stocks).to_csv(root/'stock_statistics.csv',index=False)
    pd.DataFrame(groups).to_csv(root/'target_period_statistics.csv',index=False)
    market=pd.DataFrame({'date':data.dates,'Top50':data.market,'Top100':np.nanmean(data.y,axis=1)})
    market['Additional50']=np.nanmean(data.y[:,~data.top],axis=1)
    difference=market.Additional50-market.Top50;h=hac_mean(difference)
    pd.DataFrame([dict(comparison='Additional50-Top50 daily mean',**h)]).to_csv(root/'universe_comparison.csv',index=False)
    rolls=[]
    for universe in ['Top50','Top100','Additional50']:
        for w in [20,60,120]:
            rolls.append(pd.DataFrame({'date':data.dates,'universe':universe,'window':w,'rolling_mean':market[universe].rolling(w).mean(),'rolling_std':market[universe].rolling(w).std()}))
    rolling=pd.concat(rolls);rolling.to_csv(root/'rolling_target_statistics.csv',index=False)
    mfeat=np.asarray(data.x[:,data.names.index('cross__market_mean')]).reshape(-1,data.nstocks)[:,0]
    vol=np.nanmean(np.asarray(data.x[:,data.names.index('price__volatility_20')]).reshape(-1,data.nstocks),axis=1)
    assignments=known_regimes(data.dates,mfeat,vol);assignments.to_csv(root/'regime_assignments.csv',index=False)
    reg=meta.copy();reg['regime']=np.repeat(assignments.regime.to_numpy(),data.nstocks);reg['regime_schema']=np.repeat(assignments.regime_schema.to_numpy(),data.nstocks)
    reg=reg.loc[reg.stock_id.isin(data.top50)]
    pd.DataFrame([dict(regime_schema=schema,regime=name,**stats_row(x)) for (schema,name),x in reg.groupby(['regime_schema','regime'])]).to_csv(root/'regime_target_statistics.csv',index=False)
    meta.loc[meta.realized_return.abs().nlargest(100).index,['date','stock_id','realized_return']].to_csv(root/'extreme_returns.csv',index=False)
    # No forward-fill is used to make stationarity tests run: use longest valid run.
    tests=[]
    entities=[('market_Top50',data.market)]+[(stock,data.y[:,i]) for i,stock in enumerate(data.ids)]
    for name,series in entities:
        tests.append(series_diagnostics(series,name,'all_history'))
        for year in [2022,2023,2024,2025,2026]:
            mask=data.dates.year==year
            tests.append(series_diagnostics(np.asarray(series)[mask],name,str(year)))
    frame=pd.DataFrame(tests)
    for col in ['ar1_p','adf_p','kpss_p','ljung_box_20_p','arch_p']:
        for period,idx in frame.groupby('period').groups.items():
            q=fdr(frame.loc[idx,[col]].rename(columns={col:'p'}))
            frame.loc[idx,col+'_q_bh']=q.q_bh.to_numpy();frame.loc[idx,col+'_q_by']=q.q_by.to_numpy()
    frame.to_csv(root/'time_series_tests.csv',index=False)
    # ACF/PACF plots use exactly the same contiguous sample reported above.
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig,axes=plt.subplots(2,2,figsize=(13,8))
    for name in ['Top50','Top100','Additional50']:
        r=meta.loc[meta.stock_id.isin(data.top50 if name=='Top50' else (data.ids if name=='Top100' else [s for s in data.ids if s not in data.top50])),'realized_return'].dropna()
        axes[0,0].hist(r,bins=np.linspace(-.08,.08,120),density=True,histtype='step',label=name)
    axes[0,0].set(title='Returns: display limited to +/-8%; statistics untrimmed');axes[0,0].legend()
    q=meta.realized_return.dropna().to_numpy();stats.probplot(q,dist='norm',plot=axes[0,1]);axes[0,1].set_title('Untrimmed return normal Q-Q')
    for w in [20,60,120]:
        z=rolling.loc[(rolling.universe=='Top50')&(rolling.window==w)]
        axes[1,0].plot(z.date,z.rolling_mean*10000,label=str(w))
    axes[1,0].set(title='Top50 rolling mean return',ylabel='bps');axes[1,0].legend()
    for name in ['Top50','Additional50']:axes[1,1].plot(market.date,market[name].rolling(60).std()*10000,label=name)
    axes[1,1].set(title='60-day daily-portfolio volatility',ylabel='bps');axes[1,1].legend()
    fig.tight_layout();fig.savefig(root/'return_distribution.png',dpi=130);plt.close(fig)
    fig,axes=plt.subplots(2,2,figsize=(12,7));v=longest_run(data.market)
    for j,(series,label) in enumerate([(v,'market return'),(v*v,'squared market return')]):
        a,ci=acf(series,nlags=20,alpha=.05,fft=True);pa,pci=pacf(series,nlags=20,alpha=.05,method='ywm')
        for ax,vals,bands,title in [(axes[j,0],a,ci,'ACF'),(axes[j,1],pa,pci,'PACF')]:
            ax.stem(np.arange(21),vals);ax.fill_between(np.arange(21),bands[:,0]-vals,bands[:,1]-vals,alpha=.2);ax.set_title(label+' '+title)
    fig.tight_layout();fig.savefig(root/'acf_pacf.png',dpi=130);plt.close(fig)
    return dict(target_rows=len(meta),time_series_tests=len(frame),regime_threshold_training_end='2023-12-31')
