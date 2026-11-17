"""Date-aware predictive diagnostics; selectors below always fit training rows."""
import hashlib
import numpy as np
import pandas as pd
from scipy.stats import rankdata
from sklearn.feature_selection import mutual_info_regression
from sklearn.decomposition import PCA
from src.statistical_research.core import hac_mean,fdr,mbb_mean


def corr(a,b,axis):
    ok=np.isfinite(a)&np.isfinite(b);n=ok.sum(axis=axis)
    aa=np.where(ok,a,0);bb=np.where(ok,b,0)
    ma=np.divide(aa.sum(axis=axis),n,out=np.zeros_like(n,dtype=float),where=n>0)
    mb=np.divide(bb.sum(axis=axis),n,out=np.zeros_like(n,dtype=float),where=n>0)
    da=np.where(ok,a-np.expand_dims(ma,axis),0);db=np.where(ok,b-np.expand_dims(mb,axis),0)
    denom=np.sqrt((da*da).sum(axis=axis)*(db*db).sum(axis=axis))
    return np.divide((da*db).sum(axis=axis),denom,out=np.full_like(denom,np.nan,dtype=float),where=(denom>1e-14)&(n>=10))


def training_select(data,rows,profile='finance',max_features=None):
    if profile=='finance':return data.finance_idx.copy()
    a=np.asarray(data.x[rows],dtype=float);med=np.nanmedian(a,axis=0);med=np.where(np.isfinite(med),med,0)
    a=np.where(np.isfinite(a),a,med);std=a.std(axis=0);valid=np.flatnonzero(std>1e-9)
    if profile=='full':return np.arange(len(data.names))
    if not len(valid):return data.finance_idx.copy()
    z=(a[:,valid]-a[:,valid].mean(axis=0))/std[valid]
    c=z.T@z/len(z);keep=[]
    for j in range(len(valid)):
        if not keep or np.max(np.abs(c[j,keep]))<.98:keep.append(j)
    dedup=valid[keep]
    if profile in ['dedup','pca']:return dedup
    # Time-series association is tested with dates as the sampling unit.
    y=data.meta.realized_return.iloc[rows].to_numpy();dates=data.date_code[rows];scores=[]
    for j in dedup:
        v=np.asarray(data.x[rows,j],float);v=np.where(np.isfinite(v),v,med[j]);sd=v.std()
        influence=(v-v.mean())/max(sd,1e-12)*(y-y.mean())/max(y.std(),1e-12)
        daily=pd.Series(influence).groupby(dates).mean();h=hac_mean(daily)
        chunks=np.array_split(daily.to_numpy(),3)
        stable=sum(np.sign(np.mean(x))==np.sign(h['mean']) for x in chunks)>=2
        scores.append(dict(index=int(j),p=h['p'],effect=h['mean'],stable=stable))
    score=fdr(pd.DataFrame(scores))
    # Relative effects can be stable even when common-direction TS effects are
    # weak. Compute date-level cross-sectional rank IC in training only.
    date_ids=np.unique(dates);di=np.searchsorted(date_ids,dates);si=rows%data.nstocks
    cx=np.full((len(date_ids),data.nstocks,len(dedup)),np.nan)
    cy=np.full((len(date_ids),data.nstocks,1),np.nan)
    cx[di,si,:]=np.asarray(data.x[rows][:,dedup],float);cy[di,si,0]=y
    daily_ic=corr(rankdata(cx,axis=1,nan_policy='omit'),rankdata(cy,axis=1,nan_policy='omit'),axis=1)
    cs=[]
    for k,j in enumerate(dedup):
        h=hac_mean(daily_ic[:,k]);parts=np.array_split(daily_ic[:,k],3)
        stable=sum(np.sign(np.nanmean(v))==np.sign(h['mean']) for v in parts)==3
        cs.append(dict(index=int(j),p=h['p'],cs_effect=h['mean'],cs_stable=stable))
    cs=fdr(pd.DataFrame(cs)).rename(columns={'q_by':'cs_q_by','q_bh':'cs_q_bh'})
    score=score.merge(cs[['index','cs_effect','cs_stable','cs_q_by','cs_q_bh']],on='index')
    eligible=((score.q_by<=.1)&score.stable)|((score.cs_q_by<=.1)&score.cs_stable)
    chosen=score.loc[eligible].copy();chosen['strength']=chosen[['effect','cs_effect']].abs().max(axis=1)
    chosen=chosen.sort_values('strength',ascending=False)
    if chosen.empty:return data.finance_idx.copy()  # Explicit no-discovery fallback; never an outer winner.
    return chosen['index'].to_numpy(int)[:(max_features or data.cfg['feature_max'])]


def run(data):
    root=data.root;t=len(data.dates);n=data.nstocks;p=len(data.names);top=data.top
    yy=data.y[:,top];m=data.market;res=yy-m[:,None]
    stats_rows=[];ic_rows=[];cs_all=np.full((t,p),np.nan,dtype=np.float32)
    # Full-history diagnostics are descriptive. Nothing here is reused to fit
    # selectors; training_select recomputes its estimates inside each split.
    for start in range(0,p,16):
        cols=np.arange(start,min(start+16,p));a=np.asarray(data.x[:,cols],float).reshape(t,n,len(cols))[:,top,:]
        y=yy[:,:,None];r=res[:,:,None]
        cs=corr(a,y,axis=1)
        ar=rankdata(a,axis=1,nan_policy='omit');yr=rankdata(y,axis=1,nan_policy='omit')
        ic=corr(ar,yr,axis=1);cs_all[:,cols]=ic
        ts=corr(a,y,axis=0);ts_res=corr(a,r,axis=0)
        time_rank=corr(rankdata(a,axis=0,nan_policy='omit'),rankdata(y,axis=0,nan_policy='omit'),axis=0)
        mean=np.nanmean(a,axis=1)
        for k,j in enumerate(cols):
            name=data.names[j];v=a[:,:,k];daily=mean[:,k]
            market_r=corr(daily[:,None],m[:,None],axis=0)[0]
            good=np.isfinite(daily)&np.isfinite(m)
            if good.sum()>20 and np.std(daily[good])>1e-10:
                influence=(daily[good]-daily[good].mean())/daily[good].std()*(m[good]-m[good].mean())/m[good].std()
                mh=hac_mean(influence)
            else:mh=dict(mean=np.nan,p=np.nan,low=np.nan,high=np.nan)
            # Demean/standardize within stock and average daily influences.
            va=(v-np.nanmean(v,axis=0))/np.where(np.nanstd(v,axis=0)>1e-10,np.nanstd(v,axis=0),np.nan)
            ystd=(yy-np.nanmean(yy,axis=0))/np.nanstd(yy,axis=0)
            daily_inf=np.nanmean(va*ystd,axis=1);h=hac_mean(daily_inf)
            stats_rows.append(dict(feature=name,pearson_within_stock_mean=np.nanmean(ts[:,k]),spearman_within_stock_mean=np.nanmean(time_rank[:,k]),
                residual_pearson_within_stock_mean=np.nanmean(ts_res[:,k]),ts_effect=h['mean'],ts_p=h['p'],ts_ci_low=h['low'],ts_ci_high=h['high'],
                market_daily_pearson=market_r,market_p=mh['p'],market_ci_low=mh['low'],market_ci_high=mh['high'],
                missing_ratio=float(np.isnan(v).mean()),cross_section_constant_ratio=float(np.mean(np.nanstd(v,axis=1)<=1e-10)),
                freshness_metadata=name.endswith(('_age_trading_days','_is_stale','_is_missing_today','_is_expired','__stale','__missing_fraction'))))
            for period,mask in [('all_history',np.ones(t,bool))]+[(str(year),data.dates.year==year) for year in range(2020,2027)]:
                z=ic[mask,k];h=hac_mean(z);std=np.nanstd(z,ddof=1)
                ic_rows.append(dict(feature=name,period=period,mean_ic=h['mean'],ic_std=std,icir=h['mean']/std if std>1e-12 else np.nan,
                    icir_annualized=False,n_dates=h['n'],ci_low=h['low'],ci_high=h['high'],p=h['p']))
    frame=pd.DataFrame(stats_rows)
    for name in ['ts','market']:
        q=fdr(frame[[name+'_p']].rename(columns={name+'_p':'p'}));frame[name+'_q_bh']=q.q_bh;frame[name+'_q_by']=q.q_by
    icframe=pd.DataFrame(ic_rows)
    for period,idx in icframe.groupby('period').groups.items():
        q=fdr(icframe.loc[idx,['p']]);icframe.loc[idx,'q_bh']=q.q_bh.to_numpy();icframe.loc[idx,'q_by']=q.q_by.to_numpy()
    icframe.to_csv(root/'feature_ic.csv',index=False)
    np.save(data.work/'daily_ic.npy',cs_all)
    # MI is on a date-balanced development-training subset, not OOS labels.
    train=data.rows('2024-01-01',504);rng=np.random.default_rng(data.cfg['seed'])
    days=np.unique(data.date_code[train]);selected_days=rng.choice(days,size=min(len(days),data.cfg['mi_max_dates']),replace=False)
    sample=np.concatenate([rng.choice(train[data.date_code[train]==d],size=min(10,len(train[data.date_code[train]==d])),replace=False) for d in selected_days])
    med=np.nanmedian(np.asarray(data.x[train],float),axis=0);med=np.where(np.isfinite(med),med,0)
    sample_x=np.asarray(data.x[sample],float);sample_x=np.where(np.isfinite(sample_x),sample_x,med)
    active=np.flatnonzero(sample_x.std(axis=0)>1e-9);unique={};representative=[]
    for j in active:
        key=hashlib.sha256(sample_x[:,j].tobytes()).hexdigest()
        if key not in unique:unique[key]=int(j);representative.append(j)
    mi=np.zeros(p)
    if len(representative):
        mi_values=mutual_info_regression(sample_x[:,representative],data.meta.realized_return.iloc[sample],random_state=42,n_neighbors=5,
            discrete_features=np.array([len(np.unique(sample_x[:,j]))<=20 for j in representative]),n_jobs=data.cfg['n_jobs'])
        for j,val in zip(representative,mi_values):mi[j]=val
        for j in active:mi[j]=mi[unique[hashlib.sha256(sample_x[:,j].tobytes()).hexdigest()]]
    frame['mi_train_date_balanced']=mi;frame['mi_rows']=len(sample);frame['mi_has_cluster_valid_pvalue']=False
    frame.to_csv(root/'feature_statistics.csv',index=False)
    roll_file=root/'rolling_ic.csv';first=True
    for j,name in enumerate(data.names):
        if np.isfinite(cs_all[:,j]).sum()<60:continue
        s=pd.Series(cs_all[:,j],index=data.dates)
        for w in ([20,60,120] if name in data.finance else [60]):
            a=pd.DataFrame({'date':data.dates,'feature':name,'window':w,'rolling_ic':s.rolling(w,min_periods=max(10,w//2)).mean().to_numpy()})
            a.to_csv(roll_file,mode='w' if first else 'a',header=first,index=False);first=False
    # Redundancy/PCA/VIF are reference-train estimates, never fitted all-history.
    a=np.asarray(data.x[train],float);a=np.where(np.isfinite(a),a,med);std=a.std(axis=0)
    active=np.flatnonzero(std>1e-9);z=(a[:,active]-a[:,active].mean(axis=0))/std[active];c=z.T@z/len(z)
    pd.DataFrame(c,index=np.array(data.names)[active],columns=np.array(data.names)[active]).to_csv(root/'correlation_matrix.csv')
    cluster=np.full(p,-1);reps=[]
    for k,j in enumerate(active):
        match=[r for r in reps if abs(c[k,r])>=.98]
        if match:cluster[j]=cluster[active[match[0]]]
        else:cluster[j]=len(reps);reps.append(k)
    redundant=pd.DataFrame({'feature':data.names,'train_std':std,'constant':std<1e-9,'near_constant':std<1e-5,'cluster':cluster,
        'cluster_representative':[bool(j in active[reps]) for j in range(p)],'vif':np.nan,'vif_status':'not_in_financial_vif_subset'})
    inds=[j for j in data.finance_idx if std[j]>1e-9];zz=(a[:,inds]-a[:,inds].mean(axis=0))/std[inds];cc=zz.T@zz/len(zz)
    for k,j in enumerate(inds):
        other=np.arange(len(inds))!=k;r=cc[k,other];r2=float(r@np.linalg.pinv(cc[np.ix_(other,other)])@r)
        redundant.loc[j,'vif']=1/max(1-r2,1e-12);redundant.loc[j,'vif_status']='train_only_finance_subset'
    redundant.to_csv(root/'feature_redundancy.csv',index=False)
    eigen=np.maximum(np.linalg.eigvalsh(c),0);probs=eigen/max(eigen.sum(),1e-12);eff=float(np.exp(-np.sum(probs[probs>0]*np.log(probs[probs>0]))))
    small=z[:,reps];pca=PCA(n_components=.95,svd_solver='full').fit(small)
    pd.DataFrame({'component':np.arange(1,len(pca.explained_variance_ratio_)+1),'explained_variance_ratio':pca.explained_variance_ratio_,
        'cumulative_explained':np.cumsum(pca.explained_variance_ratio_),'effective_rank_full':eff,'reference_train_end':'2023-12-31',
        'nonconstant_features':len(active),'dedup_features':len(reps)}).to_csv(root/'pca_analysis.csv',index=False)
    # Quantile curves: train-only cutpoints, target direction learned in train.
    quantiles=[]
    for fold in data.cfg['outer_folds']:
        tr=data.rows(fold['start'],504,top50=True);te=data.test_rows(fold['start'],fold['end'])
        chosen=training_select(data,tr,'statistical',8);features=list(dict.fromkeys(data.finance+list(np.array(data.names)[chosen])))
        for name in features:
            j=data.names.index(name);tv=np.asarray(data.x[tr,j],float);vv=np.asarray(data.x[te,j],float)
            if np.isfinite(tv).sum()<100 or np.nanstd(tv)<1e-10:continue
            cuts=np.unique(np.nanquantile(tv,[.2,.4,.6,.8]));tb=np.digitize(tv,cuts);vb=np.digitize(vv,cuts)
            for b in range(len(cuts)+1):
                a=tr[(tb==b)&np.isfinite(tv)];q=te[(vb==b)&np.isfinite(vv)]
                if len(a)<20 or len(q)<5:continue
                mean=data.meta.realized_return.iloc[a].mean();r=data.meta.realized_return.iloc[q];pred=int(mean>0)
                daily=pd.DataFrame({'date':data.meta.date.iloc[q].to_numpy(),'r':r.to_numpy()}).groupby('date').r.mean()
                lo,hi=mbb_mean(daily)
                quantiles.append(dict(fold=fold['start'],feature=name,bin=b,cutpoints=str(cuts.tolist()),training_mean=mean,prediction=pred,
                    rows=len(q),days=len(daily),mean_return=r.mean(),up_probability=r.gt(0).mean(),mean_abs_return=r.abs().mean(),
                    bucket_score=(2*pred-1)*r.mean(),return_ci_low=lo,return_ci_high=hi,
                    score_contribution=(2*pred-1)*r.sum()/len(te)))
    quant=pd.DataFrame(quantiles);quant.to_csv(root/'feature_quantile_results.csv',index=False)
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig,axes=plt.subplots(1,2,figsize=(13,5));show=np.arange(min(60,len(active)))
    im=axes[0].imshow(c[np.ix_(show,show)],vmin=-1,vmax=1,cmap='coolwarm');fig.colorbar(im,ax=axes[0]);axes[0].set_title('First 60 nonconstant features: train-only correlations')
    axes[1].plot(np.arange(1,len(pca.explained_variance_ratio_)+1),np.cumsum(pca.explained_variance_ratio_));axes[1].set(title='Deduplicated PCA explained variance',xlabel='Components',ylabel='Cumulative proportion')
    fig.tight_layout();fig.savefig(root/'redundancy_pca.png',dpi=130);plt.close(fig)
    fig,axes=plt.subplots(2,1,figsize=(13,8))
    important=[n for n in data.finance if np.isfinite(cs_all[:,data.names.index(n)]).sum()>60][:8]
    for name in important:axes[0].plot(data.dates,pd.Series(cs_all[:,data.names.index(name)]).rolling(60,min_periods=30).mean(),label=name,linewidth=.8)
    axes[0].set_title('60-day cross-sectional rank IC');axes[0].legend(fontsize=6,ncol=2)
    for name in data.finance[:8]:
        v=quant.loc[quant.feature==name].groupby('bin').mean_return.mean()
        if len(v):axes[1].plot(v.index,v*10000,marker='.',label=name)
    axes[1].set(title='Outer quantile returns: train cutpoints, descriptive pooled folds',ylabel='bps');axes[1].legend(fontsize=6,ncol=2)
    fig.tight_layout();fig.savefig(root/'ic_quantile.png',dpi=130);plt.close(fig)
    return dict(features=p,reference_nonconstant=len(active),dedup_features=len(reps),effective_rank=eff,mi_rows=len(sample),quantile_rows=len(quant))
