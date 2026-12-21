"""Frozen data, date-block inference and resumable research provenance."""
import hashlib
import json
import os
import time
from pathlib import Path
from datetime import datetime
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd
from scipy import stats
from statsmodels.stats.multitest import multipletests

from src.common import ROOT,digest,json_write
from src.features.pipeline import columns
from src.features.freshness import META_SUFFIXES


def resolve(value):
    p=Path(value);return p if p.is_absolute() else ROOT/p


def load_config(file):
    cfg=json.loads(Path(file).read_text())
    for key,env in [('reports','ML_RESEARCH_REPORTS'),('artifacts','ML_RESEARCH_ARTIFACTS'),('data_root','ML_PROJECT_DATA_ROOT')]:
        if os.environ.get(env): cfg[key]=os.environ[env]
    cfg['_config_file']=str(Path(file).resolve())
    return cfg


def protected_files():
    from src.artifacts.paths import model_path
    pointers=[ROOT/'artifacts/models/current.json']
    files=[]
    for pointer in pointers:
        if not pointer.exists(): continue
        model,_=model_path(pointer)
        files += [pointer,model,model.with_suffix('.json')]
    files += list((ROOT/'submissions').glob('*'))
    # Raw and historical snapshots are never traversed for writes by this package.
    return {str(p.relative_to(ROOT)):digest(p) for p in files if p.is_file()}


def verify_protected(before):
    for name,sha in before.items():
        if digest(ROOT/name)!=sha: raise AssertionError(f'Production artifact changed: {name}')


def hac_mean(values,lag=10):
    v=np.asarray(values,dtype=float);v=v[np.isfinite(v)];n=len(v)
    if n<3:return dict(mean=float(np.mean(v)) if n else np.nan,se=np.nan,low=np.nan,high=np.nan,p=np.nan,n=n)
    mean=v.mean();u=v-mean;var=np.dot(u,u)/n
    for k in range(1,min(lag,n-1)+1): var+=2*(1-k/(lag+1))*np.dot(u[k:],u[:-k])/n
    se=np.sqrt(max(var,0)/n)
    p=2*stats.norm.sf(abs(mean/se)) if se>1e-15 else (1. if abs(mean)<1e-15 else 0.)
    return dict(mean=float(mean),se=float(se),low=float(mean-1.96*se),high=float(mean+1.96*se),p=float(p),n=n)


def mbb_mean(values,samples=1000,seed=42,block=10):
    v=np.asarray(values,float);v=v[np.isfinite(v)]
    if not len(v): return (np.nan,np.nan)
    b=min(block,len(v));rng=np.random.default_rng(seed)
    starts=rng.integers(0,len(v)-b+1,size=(samples,int(np.ceil(len(v)/b))))
    idx=(starts[...,None]+np.arange(b)).reshape(samples,-1)[:,:len(v)]
    return tuple(np.quantile(v[idx].mean(axis=1),[.025,.975]))


def fdr(frame,p='p',prefix=''):
    for method,label in [('fdr_bh','q_bh'),('fdr_by','q_by')]:
        a=frame[p].to_numpy(float);ok=np.isfinite(a);q=np.full(len(a),np.nan)
        if ok.any():q[ok]=multipletests(a[ok],method=method)[1]
        frame[prefix+label]=q
    return frame


def daily_metrics(pred):
    x=pred.copy();x['contribution']=(2*x.pred-1)*x.realized_return;x['correct']=x.pred.eq(x.y)
    d=x.groupby('date').agg(score=('contribution','mean'),accuracy=('correct','mean'),n=('pred','size'),up=('pred','sum'),signal_std=('signal','std'))
    if not d.n.eq(50).all():raise ValueError('Incomplete Top50 scoring dates')
    d['cumulative_score']=d.score.cumsum();d['drawdown']=d.cumulative_score-d.cumulative_score.cummax().clip(lower=0)
    for w in [20,60,120]:d[f'rolling_{w}']=d.score.rolling(w,min_periods=w).mean()
    return d


def summary(d):
    lo,hi=mbb_mean(d.score)
    return dict(score=float(d.score.mean()),accuracy=float(d.accuracy.mean()),mean_daily_score=float(d.score.mean()),
        cumulative_score=float(d.score.sum()),daily_std=float(d.score.std()),positive_day_ratio=float(d.score.gt(0).mean()),
        max_drawdown=float(-d.drawdown.min()),all_down_ratio=float(d.up.eq(0).mean()),all_up_ratio=float(d.up.eq(50).mean()),
        ci_low=lo,ci_high=hi,days=len(d))


class Data:
    def __init__(self,cfg):
        self.cfg=cfg;self.root=resolve(cfg['reports']);self.work=resolve(cfg['artifacts'])
        self.root.mkdir(parents=True,exist_ok=True);self.work.mkdir(parents=True,exist_ok=True)
        manifest=json.loads(resolve(cfg['source_manifest']).read_text())
        self.snapshot=json.loads(resolve(cfg['source_snapshot_protocol']).read_text())['snapshot_id']
        source=ROOT/'artifacts/feature_cache'/f"{manifest['feature_cache_key']}.pkl"
        self.source=source
        small=self.work/'panel.pkl';array=self.work/'features.npy'
        meta_file=self.work/'data_manifest.json'
        if small.exists() and array.exists() and meta_file.exists():
            dm=json.loads(meta_file.read_text());self.names=dm['features'];self.meta=pd.read_pickle(small)
            if dm['source_sha256']!=digest(source):raise ValueError('Frozen feature cache changed')
        else:
            frame=pd.read_pickle(source)
            if frame.attrs.get('freshness_variant')!='C':raise ValueError('Expected C freshness features')
            self.names=columns(frame,'F')
            self.meta=frame[['date','stock_id','y','realized_return','label_available_date']].copy()
            self.meta.stock_id=self.meta.stock_id.astype(str)
            # NPY is portable; memmap avoids repeatedly copying 600 MB.
            out=np.lib.format.open_memmap(array,mode='w+',dtype=np.float32,shape=(len(frame),len(self.names)))
            for j in range(0,len(self.names),32):out[:,j:j+32]=frame[self.names[j:j+32]].to_numpy(dtype=np.float32)
            out.flush();del out,frame
            self.meta.to_pickle(small)
            dm=dict(source_file=str(source.relative_to(ROOT)),source_sha256=digest(source),features=self.names,snapshot_id=self.snapshot,
                float_storage='float32 numeric cache; fitter dtype depends on preprocessing and estimator; original float64 targets and frozen cache preserved')
            json_write(meta_file,dm)
        self.x=np.load(array,mmap_mode='r');self.meta=self.meta.reset_index(drop=True)
        self.meta['row']=np.arange(len(self.meta));self.dates=pd.DatetimeIndex(sorted(self.meta.date.unique()))
        self.ids=sorted(self.meta.stock_id.unique());self.nstocks=len(self.ids)
        if len(self.meta)!=len(self.dates)*self.nstocks:raise ValueError('Need complete feature grid (labels may be missing)')
        expected=self.meta.sort_values(['date','stock_id']).index.to_numpy()
        if not np.array_equal(expected,np.arange(len(self.meta))):raise ValueError('Unexpected row ordering')
        info=json.loads(resolve('fin_pred_data/data/info.json').read_text());self.top50=list(map(str,info['Top50@Y']))
        self.top=np.array([s in self.top50 for s in self.ids]);self.date_code=np.repeat(np.arange(len(self.dates)),self.nstocks)
        self.y=self.meta.realized_return.to_numpy(float).reshape(-1,self.nstocks)
        self.labels=self.meta.y.to_numpy(float).reshape(-1,self.nstocks)
        complete=np.isfinite(self.y[:,self.top]).all(axis=1)&np.isfinite(self.labels[:,self.top]).all(axis=1)
        self.market=np.where(complete,np.mean(self.y[:,self.top],axis=1),np.nan)
        avail=self.meta.label_available_date.to_numpy().reshape(-1,self.nstocks)
        self.market_available=np.max(avail[:,self.top],axis=1)
        self.released_market=np.full((len(self.dates),3),np.nan)
        for i,day in enumerate(self.dates):
            known=np.flatnonzero(np.isfinite(self.market)&(self.market_available<=day.to_datetime64())&(self.dates<day))
            for k in range(min(3,len(known))):self.released_market[i,k]=self.market[known[-k-1]]
        reference=pd.read_csv(resolve(cfg['reference_oof']),usecols=['date','model'],parse_dates=['date'])
        self.validation_dates=pd.DatetimeIndex(sorted(reference.loc[reference.model=='elastic','date'].unique()))
        self.base_features=[n for n in self.names if not n.endswith(META_SUFFIXES+('__stale','__missing_fraction','__age_days'))]
        self.finance=[n for n in self.base_features if n in FINANCE]
        self.finance_idx=np.array([self.names.index(n) for n in self.finance])
        self.stage_status={}

    def rows(self,cutoff,window=504,top50=False):
        cutoff=pd.Timestamp(cutoff);m=self.meta
        ok=(m.date<cutoff)&(m.label_available_date<=cutoff)&m.realized_return.notna()&m.y.isin([0,1])
        if top50:ok &= m.stock_id.isin(self.top50)
        ix=np.flatnonzero(ok);days=np.sort(m.date.iloc[ix].unique())
        if window and len(days)>window:ix=ix[m.date.iloc[ix].to_numpy()>=days[-window]]
        return ix

    def test_rows(self,start,end):
        m=self.meta;return np.flatnonzero(m.date.between(start,end)&m.date.isin(self.validation_dates)&m.stock_id.isin(self.top50))

    def inner_splits(self,cutoff):
        available=self.rows(cutoff,0);days=np.sort(self.meta.date.iloc[available].unique())
        n=self.cfg['inner_windows'];w=self.cfg['inner_days'];out=[]
        for k in range(n):
            a=len(days)-(n-k)*w;b=a+w
            start=pd.Timestamp(days[a]);end=pd.Timestamp(days[b-1])
            val=self.test_complete_between(start,end,cutoff)
            out.append((start,val))
        return out

    def test_complete_between(self,start,end,label_cutoff):
        m=self.meta;ok=m.date.between(start,end)&m.stock_id.isin(self.top50)&m.realized_return.notna()&m.y.isin([0,1])&(m.label_available_date<=pd.Timestamp(label_cutoff))
        count=m.loc[ok].groupby('date').stock_id.nunique();days=count.index[count==50]
        return np.flatnonzero(ok&m.date.isin(days))


FINANCE=[
'price__intraday','price__ret_1','price__momentum_3','price__momentum_5','price__momentum_20','price__momentum_60',
'price__volatility_5','price__volatility_20','price__volatility_40','price__volatility_60','price__range','price__gap','price__location',
'technical__rsi','technical__RSI_latest_valid','technical__macd','technical__MACD_latest_valid','technical__atr','technical__bb_position',
'volume__成交股數_change','volume__成交股數_surprise_5','volume__成交股數_surprise_20','volume__price_volume',
'institutional__flow_0_ratio','institutional__flow_0_sum_ratio_5','institutional__flow_1_ratio','institutional__flow_1_sum_ratio_5',
'institutional__foreign_holding_change','global__^GSPC__ret_1','global__^IXIC__ret_1','global__^VIX__level','global__^VIX__ret_1',
'global__^TWII__ret_1','global__^KS11__ret_1','global__TX_OI__change','cross__relative_strength','cross__return_rank',
'cross__market_mean','cross__dispersion','cross__volatility_rank','cross__volume_rank','cross__beta_60','interaction__vix_momentum']
