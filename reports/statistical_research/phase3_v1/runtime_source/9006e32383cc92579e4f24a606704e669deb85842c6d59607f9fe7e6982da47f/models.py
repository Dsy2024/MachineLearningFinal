"""Statistical candidate estimators; no production registry/pointer mutations."""
from dataclasses import dataclass,field
import warnings
import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler,OneHotEncoder,SplineTransformer
from sklearn.decomposition import PCA
from sklearn.linear_model import LinearRegression,Ridge,ElasticNet,BayesianRidge,HuberRegressor,LogisticRegression
from statsmodels.tsa.api import VAR
from arch import arch_model

from src.statistical_research.features import training_select


@dataclass
class View:
    x:np.ndarray
    stock:np.ndarray
    dates:np.ndarray


def returns_probability(model):
    return model.class_probability and model.kind not in ['market','two_stage']


def view(data,rows):return View(np.asarray(data.x[rows]),data.meta.stock_id.iloc[rows].to_numpy(),data.meta.date.iloc[rows].to_numpy())


class Encoder:
    def __init__(self,indices,stock=False,pca=None,spline=False,scale_stock=True):
        self.indices=np.asarray(indices);self.stock=stock;self.npc=pca;self.spline=spline;self.scale_stock=scale_stock
    def fit(self,v):
        self.imputer=SimpleImputer(strategy='median',add_indicator=True,keep_empty_features=True)
        a=self.imputer.fit_transform(v.x[:,self.indices]);self.scaler=StandardScaler();a=self.scaler.fit_transform(a)
        self.pca=PCA(n_components=min(self.npc,a.shape[1],len(a)-1),svd_solver='full') if self.npc else None
        if self.pca:a=self.pca.fit_transform(a)
        self.splines=SplineTransformer(n_knots=4,degree=3,knots='quantile',include_bias=False) if self.spline else None
        if self.splines:a=self.splines.fit_transform(a)
        self.numeric_count=a.shape[1]
        self.onehot=OneHotEncoder(handle_unknown='ignore',sparse_output=False) if self.stock else None
        self.stock_scaler=None
        if self.onehot:
            b=self.onehot.fit_transform(v.stock.reshape(-1,1))
            if self.scale_stock:self.stock_scaler=StandardScaler();b=self.stock_scaler.fit_transform(b)
            a=np.column_stack([a,b])
        return a
    def names(self,data):
        names=list(self.imputer.get_feature_names_out([data.names[j] for j in self.indices]))
        if self.pca:names=[f'factor_{i+1}' for i in range(self.pca.n_components_)]
        if self.splines:names=list(self.splines.get_feature_names_out(names))
        if self.onehot:names+=['stock__'+str(s) for s in self.onehot.categories_[0]]
        return names
    def transform(self,v):
        a=self.scaler.transform(self.imputer.transform(v.x[:,self.indices]))
        if self.pca:a=self.pca.transform(a)
        if self.splines:a=self.splines.transform(a)
        if self.onehot:
            b=self.onehot.transform(v.stock.reshape(-1,1))
            if self.stock_scaler:b=self.stock_scaler.transform(b)
            a=np.column_stack([a,b])
        return a


class Preparation:
    """One split at a time; at most two dense preparations retained in RAM."""
    def __init__(self,data):self.data=data;self.cache={}
    def clear(self):self.cache.clear()
    def get(self,rows,spec):
        key=(hash(rows.tobytes()),spec.get('profile','finance'),bool(spec.get('stock',False)),spec.get('pca'),spec.get('spline',False),spec.get('scale_stock',True))
        if key in self.cache:return self.cache[key]
        if len(self.cache)>=2:self.cache.pop(next(iter(self.cache)))
        idx=training_select(self.data,rows,spec.get('profile','finance'))
        enc=Encoder(idx,stock=spec.get('stock',False),pca=spec.get('pca'),spline=spec.get('spline',False),scale_stock=spec.get('scale_stock',True))
        x=enc.fit(view(self.data,rows));self.cache[key]=(enc,x);return enc,x


def safe_history(data,date):
    date=pd.Timestamp(date)
    return np.flatnonzero(np.isfinite(data.market)&(data.dates<date)&(data.market_available<=date.to_datetime64()))


def market_columns(data):
    names=[n for n in data.finance if n.startswith('global__') or n in ['cross__market_mean','cross__dispersion']]
    names += ['price__intraday','price__momentum_5','price__volatility_20','volume__成交股數_surprise_5']
    return np.array([data.names.index(n) for n in names if n in data.names])


def market_view(data,v,arx=False,garch=None):
    cols=market_columns(data);dates=np.sort(np.unique(v.dates));x=[]
    top=np.isin(v.stock,data.top50)
    for day in dates:
        rows=(v.dates==day)&top
        if rows.sum()!=50:raise ValueError('Market feature construction requires the complete Top50 input grid')
        features=np.nanmean(v.x[rows][:,cols],axis=0)
        if arx:
            known=safe_history(data,day);lag=[data.market[known[-k-1]] if len(known)>k else np.nan for k in range(3)]
            features=np.r_[features,lag]
        if garch is not None:features=np.r_[features,garch.sigma(data,day)]
        x.append(features)
    return dates,np.asarray(x)


@dataclass
class GarchState:
    mean:float;omega:float;alpha:float;beta:float;initial:float
    cache:dict=field(default_factory=dict)
    def sigma(self,data,date):
        key=pd.Timestamp(date).isoformat()
        if key in self.cache:return self.cache[key]
        known=safe_history(data,date);h=self.initial
        for i in known:
            e=data.market[i]-self.mean;h=self.omega+self.alpha*e*e+self.beta*h
        result=float(np.sqrt(max(h,1e-12)));self.cache[key]=result
        return result


def fit_garch(data,rows):
    days=np.unique(data.date_code[rows]);known=days[np.isfinite(data.market[days])]
    r=data.market[known]*100
    fit=arch_model(r,mean='Constant',vol='GARCH',p=1,q=1,dist='normal',rescale=False).fit(disp='off',show_warning=False)
    if fit.convergence_flag!=0:raise ValueError('GARCH optimizer did not converge')
    p=fit.params
    return GarchState(float(p['mu']/100),float(p['omega']/10000),float(p['alpha[1]']),float(p['beta[1]']),float(np.var(r)/10000))


@dataclass
class Fitted:
    kind:str
    enc:object=None
    estimator:object=None
    details:dict=field(default_factory=dict)
    means:dict=field(default_factory=dict)
    intercept:float=0.
    y_mean:float=0.
    y_scale:float=1.
    market_part:object=None
    residual_part:object=None
    arx:bool=False
    garch:object=None
    target_sigma:bool=False
    class_probability:bool=False

    def predict(self,data,v):
        if self.kind=='always_down':return np.full(len(v.x),-1.)
        if self.kind=='always_up':return np.full(len(v.x),1.)
        if self.kind=='last_direction':
            # Same selection as the row-wise reference; filter the full panel
            # once per stock, then use small NumPy arrays per prediction date.
            out=np.empty(len(v.stock));m=data.meta
            for stock in np.unique(v.stock):
                h=m.loc[m.stock_id.eq(stock)&m.realized_return.notna()]
                dates=h.date.to_numpy();available=h.label_available_date.to_numpy();r=h.realized_return.to_numpy()
                for day in np.unique(v.dates[v.stock==stock]):
                    ix=np.flatnonzero((dates<day)&(available<=day))
                    out[(v.stock==stock)&(v.dates==day)]=r[ix[-1]] if len(ix) else self.intercept
            return out
        if self.kind=='historical_stock_mean':return np.array([self.means.get(s,self.intercept) for s in v.stock])
        if self.kind=='historical_market_mean':return np.full(len(v.x),self.intercept)
        if self.kind=='two_stage':
            market=self.market_part.predict(data,v);residual=self.residual_part.predict(data,v)
            universe=np.isin(v.stock,data.top50)
            for day in np.unique(v.dates):
                idx=v.dates==day;top=idx&universe
                residual[idx]-=residual[top].mean()
            return market+residual
        if self.kind=='var':
            values={}
            for day in np.unique(v.dates):
                known=safe_history(data,day);idx=known[-self.estimator.k_ar:]
                if len(idx)<self.estimator.k_ar:values[day]=self.intercept;continue
                matrix=np.column_stack([data.market[idx],self.means['macro'][idx]])
                horizon=max(1,int(np.sum((data.dates>data.dates[idx[-1]])&(data.dates<=pd.Timestamp(day)))))
                if pd.Timestamp(day)>data.dates.max():horizon+=1
                values[day]=float(self.estimator.forecast(matrix,steps=horizon)[-1,0])
            return np.array([values[d] for d in v.dates])
        if self.kind=='market':
            days,x=market_view(data,v,self.arx,self.garch);vv=View(x,np.array(['market']*len(x)),days)
            z=self.enc.transform(vv)
            if self.class_probability:
                prob=self.estimator.predict_proba(z)[:,1]
                # Calibrated to expected-return units using training magnitudes.
                yp=self.means['down']+(self.means['up']-self.means['down'])*prob
            else:yp=self.estimator.predict(z)*self.y_scale+self.y_mean
            lookup=dict(zip(days,yp));return np.array([lookup[d] for d in v.dates])
        z=self.enc.transform(v)
        if self.kind in ['panel_fixed','panel_partial']:
            pred=self.estimator.predict(z)+np.array([self.means.get(s,self.intercept) for s in v.stock])
        elif self.class_probability:return self.estimator.predict_proba(z)[:,1]
        else:pred=self.estimator.predict(z)*self.y_scale+self.y_mean
        if self.target_sigma:
            sig=np.array([self.garch.sigma(data,d) for d in v.dates]);pred*=sig
        return pred


def _estimator(kind,params,njobs):
    if kind=='ols':return LinearRegression()
    if kind=='ridge':return Ridge(alpha=params.get('alpha',100.))
    if kind=='bayesian':return BayesianRidge(max_iter=300,tol=1e-4)
    if kind=='huber':return HuberRegressor(alpha=params.get('alpha',1.),epsilon=1.35,max_iter=150,tol=1e-4)
    if kind=='logistic':return LogisticRegression(C=params.get('C',1.),max_iter=1500,tol=1e-4)
    if kind.startswith('lgb'):
        from lightgbm import LGBMRegressor,LGBMClassifier
        cls=LGBMClassifier if kind=='lgb_classifier' else LGBMRegressor
        return cls(n_estimators=80,max_depth=3,num_leaves=7,min_child_samples=100,learning_rate=.05,reg_lambda=params.get('reg_lambda',1.),
            n_jobs=njobs,verbosity=-1,random_state=42,deterministic=True,force_col_wise=True)
    if kind=='xgb_classifier':
        from xgboost import XGBClassifier
        return XGBClassifier(n_estimators=60,max_depth=3,learning_rate=.05,reg_lambda=params.get('reg_lambda',1.),tree_method='hist',n_jobs=njobs,random_state=42,device=params.get('device','cpu'))
    raise ValueError(kind)


def fit(data,rows,spec,params,prep):
    v=view(data,rows);y=data.meta.realized_return.iloc[rows].to_numpy();kind=spec['kind'];details={}
    if kind in ['always_down','always_up','last_direction','historical_stock_mean','historical_market_mean']:
        means=pd.Series(y).groupby(v.stock).mean().to_dict();days=np.unique(data.date_code[rows]);my=data.market[days]
        return Fitted(kind,means=means,intercept=float(np.nanmean(my) if kind=='historical_market_mean' else np.mean(y)))
    if kind=='two_stage':
        market_spec=dict(kind='market',_cutoff=spec['_cutoff'],method=spec.get('market_method','ridge'),arx=spec.get('arx',False),garch=spec.get('garch',False))
        m=fit(data,rows,market_spec,params,prep)
        days=data.date_code[rows];ok=np.isfinite(data.market[days]);rr=rows[ok];residual=data.meta.realized_return.iloc[rr].to_numpy()-data.market[data.date_code[rr]]
        rs=dict(kind=spec.get('residual_method','ridge'),profile='finance',stock=False,residual=True)
        if rs['kind']=='factor':rs.update(kind='ridge',profile='pca',pca=10)
        result=fit_tabular(data,rr,rs,params,prep,residual)
        if spec.get('garch'):
            # Volatility is a scale, never itself a direction. Fit normalized
            # historical residual target using parameters fitted only in train.
            sig=np.array([m.garch.sigma(data,d) for d in data.meta.date.iloc[rr]])
            result=fit_tabular(data,rr,rs,params,prep,residual/np.maximum(sig,1e-6))
            result.garch=m.garch;result.target_sigma=True
        return Fitted('two_stage',market_part=m,residual_part=result,details=dict(market=m.details,residual=result.details))
    if kind=='market':
        days=np.unique(data.date_code[rows]);eligible=days[np.isfinite(data.market[days])]
        # All market target constituents must be available by train cutoff.
        cutoff=pd.Timestamp(spec['_cutoff']);eligible=eligible[data.market_available[eligible]<=cutoff.to_datetime64()]
        rr=np.flatnonzero(np.isin(data.date_code,eligible)&data.meta.stock_id.isin(data.top50))
        garch=fit_garch(data,rr) if spec.get('garch') else None
        days,x=market_view(data,view(data,rr),spec.get('arx',False),garch)
        target=data.market[data.dates.get_indexer(days)]
        encoder=Encoder(np.arange(x.shape[1]));z=encoder.fit(View(x,np.array(['market']*len(x)),days))
        method=spec.get('method','ridge')
        if method=='elastic':
            alpha_max=float(np.max(np.abs(z.T@(target-target.mean())))/len(z)/.6)
            model=ElasticNet(alpha=max(alpha_max*params.get('alpha_ratio',.1),1e-10),l1_ratio=.6,max_iter=1000,tol=1e-4,random_state=42)
        else:model=_estimator(method,params,data.cfg['n_jobs'])
        if method=='logistic':
            model.fit(z,(target>0).astype(int));up=target[target>0].mean();down=target[target<=0].mean()
            result=Fitted('market',encoder,model,means=dict(up=float(up),down=float(down)),arx=spec.get('arx',False),garch=garch,class_probability=True)
        else:
            model.fit(z,target);result=Fitted('market',encoder,model,arx=spec.get('arx',False),garch=garch)
        result.details=dict(market_train_days=len(days),market_target='Top50 equal-weight realized return; training target only',garch=garch.__dict__ if garch else None)
        return result
    if kind=='var':
        days=np.unique(data.date_code[rows]);days=days[np.isfinite(data.market[days])]
        cols=[data.names.index(n) for n in ['global__^GSPC__ret_1','global__^VIX__ret_1']]
        macro=np.nanmean(np.asarray(data.x[:,cols],float).reshape(len(data.dates),data.nstocks,2)[:,data.top,:],axis=1)
        med=np.nanmedian(macro[days],axis=0);macro=np.where(np.isfinite(macro),macro,med)
        mat=np.column_stack([data.market[days],macro[days]])
        model=VAR(mat).fit(1,trend='c')
        return Fitted('var',estimator=model,means={'macro':macro},intercept=float(np.mean(y)),details={'lag':1,'dimensions':3,'days':len(days)})
    return fit_tabular(data,rows,spec,params,prep,y)


def fit_tabular(data,rows,spec,params,prep,y):
    kind=spec['kind'];local=dict(spec)
    if spec.get('residual'):
        # Residual targets are historical only. Prediction-time projection onto
        # zero Top50 mean occurs in Fitted.predict, without realized market input.
        local['profile']='finance'
    enc,z=prep.get(rows,local)
    ym=0.;ys=1.;target=y.copy()
    if spec.get('target_scaled'):ym=float(target.mean());ys=max(float(target.std()),1e-8);target=(target-ym)/ys
    details=dict(features=[data.names[j] for j in enc.indices],transformed_features=z.shape[1],coefficient_names=enc.names(data))
    weights=None
    if spec.get('return_weighted'):weights=np.abs(y)
    if spec.get('recency'):
        age=data.date_code[rows].max()-data.date_code[rows];weights=np.exp(-np.log(2)*age/spec['recency'])
    if kind=='elastic':
        rho=spec.get('l1_ratio',.6);alpha_max=float(np.max(np.abs(z.T@(target-target.mean())))/len(z)/rho)
        alpha=max(alpha_max*spec.get('alpha_ratio',.1),1e-10)
        model=ElasticNet(alpha=alpha,l1_ratio=rho,max_iter=1000,tol=1e-4,random_state=42)
        model.fit(z,target,sample_weight=weights)
        details.update(alpha=alpha,alpha_max=alpha_max,alpha_ratio=spec.get('alpha_ratio'),l1_ratio=rho,target_mean=ym,target_scale=ys,
            nonzero=int(np.count_nonzero(model.coef_)),n_iter=int(model.n_iter_),dual_gap=float(model.dual_gap_),coefficients=model.coef_.tolist())
    elif kind in ['panel_fixed','panel_partial']:
        stock=data.meta.stock_id.iloc[rows].to_numpy();group=pd.DataFrame(z).groupby(stock).mean();yg=pd.Series(target).groupby(stock).mean()
        center=group.reindex(stock).to_numpy();yy=target-yg.reindex(stock).to_numpy()
        model=Ridge(alpha=params.get('alpha',100.),fit_intercept=False).fit(z-center,yy)
        effects=yg.to_numpy()-group.to_numpy()@model.coef_;names=group.index.to_numpy();overall=float(np.mean(effects))
        if kind=='panel_partial':
            counts=pd.Series(stock).value_counts().reindex(names).to_numpy();error=target-(z@model.coef_+pd.Series(effects,index=names).reindex(stock).to_numpy())
            sigma2=float(np.mean(error*error));tau2=max(float(np.var(effects)-np.mean(sigma2/counts)),0)
            shrink=tau2/(tau2+sigma2/counts+1e-15);effects=overall+shrink*(effects-overall)
            details.update(partial_pool_tau2=tau2,noise_variance=sigma2,mean_shrinkage=float(shrink.mean()))
        return Fitted(kind,enc,model,details=details,means=dict(zip(names,effects)),intercept=overall)
    else:
        model=_estimator(kind,params,data.cfg['n_jobs'])
        target=data.meta.y.iloc[rows].to_numpy(int) if kind in ['logistic','lgb_classifier','xgb_classifier'] else target
        kwargs={'sample_weight':weights} if weights is not None else {}
        model.fit(z,target,**kwargs)
        if hasattr(model,'coef_'):details['nonzero']=int(np.count_nonzero(model.coef_))
    details.update(weight_rule='abs(original realized_return), unnormalized, zero weights retained' if spec.get('return_weighted') else ('exponential_recency_training_only' if spec.get('recency') else 'uniform'),
        y_mean=ym,y_scale=ys)
    return Fitted(kind,enc,model,details=details,y_mean=ym,y_scale=ys,class_probability=kind in ['logistic','lgb_classifier','xgb_classifier'])


def candidates(cfg):
    out=[]
    def add(name,stage,kind,grid=None,**kw):out.append(dict(name=name,stage=stage,kind=kind,grid=grid or [{}],**kw))
    for name in ['always_up','always_down','last_direction','historical_stock_mean','historical_market_mean']:add(name,'baseline',name)
    for profile in ['full','dedup','statistical','pca','finance']:
        add('ridge_'+profile,'D','ridge',[{'alpha':10.},{'alpha':1000.}],profile=profile,stock=True,pca=10 if profile=='pca' else None)
    add('ols_finance','D','ols',profile='finance')
    add('bayesian_finance','D','bayesian',profile='finance')
    add('huber_finance','D','huber',[{'alpha':.1},{'alpha':10.}],profile='finance')
    for rho in cfg['l1_ratios']:
        for ratio in cfg['alpha_ratios']:
            add(f'elastic_finance_l1_{rho:g}_ratio_{ratio:g}','D','elastic',profile='finance',stock=True,l1_ratio=rho,alpha_ratio=ratio)
    for ratio in cfg['alpha_ratios']:
        add(f'elastic_scaled_ratio_{ratio:g}','D','elastic',profile='finance',stock=True,l1_ratio=.6,alpha_ratio=ratio,target_scaled=True)
        add(f'elastic_full_ratio_{ratio:g}','D','elastic',profile='full',stock=True,scale_stock=False,l1_ratio=.6,alpha_ratio=ratio)
    for weighted in [False,True]:
        add('logistic_'+('return_raw' if weighted else 'unweighted'),'D','logistic',[{'C':1.},{'C':100.}],profile='finance',stock=True,return_weighted=weighted)
    # Windows vary one reference family only; no model/window Cartesian product.
    for window in cfg['training_windows']:
        if window==504:continue
        add(f'ridge_window_{window or "expanding"}','D','ridge',[{'alpha':10.},{'alpha':1000.}],profile='finance',stock=True,window=window)
    add('ridge_recency_126','D','ridge',[{'alpha':10.},{'alpha':1000.}],profile='finance',stock=True,recency=126)
    add('ridge_top50_only','D','ridge',[{'alpha':10.},{'alpha':1000.}],profile='finance',stock=True,top50=True)
    for method in ['ols','ridge','elastic','logistic','huber','bayesian']:
        grid=[{'alpha_ratio':.1},{'alpha_ratio':.01}] if method=='elastic' else ([{'alpha':10.},{'alpha':1000.}] if method=='ridge' else ([{'C':1.},{'C':100.}] if method=='logistic' else [{}]))
        add('market_'+method,'E','market',grid,method=method)
    add('market_arx','E','market',[{'alpha':10.},{'alpha':1000.}],method='ridge',arx=True)
    add('market_var','E','var')
    for residual in ['ols','ridge','elastic','panel_fixed','panel_partial','factor']:
        add('two_stage_'+residual,'E','two_stage',[{'alpha':10.},{'alpha':1000.}],market_method='ridge',residual_method=residual,arx=True)
    add('panel_fixed_direct','E','panel_fixed',[{'alpha':10.},{'alpha':1000.}],profile='finance')
    add('panel_partial_direct','E','panel_partial',[{'alpha':10.},{'alpha':1000.}],profile='finance')
    add('two_stage_garch','E','two_stage',[{'alpha':10.},{'alpha':1000.}],market_method='ridge',residual_method='ridge',arx=True,garch=True)
    add('gam_spline','F','ridge',[{'alpha':10.},{'alpha':1000.}],profile='finance',spline=True)
    add('lgb_regression','F','lgb_regressor',[{'reg_lambda':0.},{'reg_lambda':1.}],profile='finance')
    for kind in ['lgb_classifier','xgb_classifier']:
        for weighted in [False,True]:add(kind+('_return_raw' if weighted else '_unweighted'),'F',kind,[{'reg_lambda':0.,'device':cfg.get('xgb_device','cpu')},{'reg_lambda':1.,'device':cfg.get('xgb_device','cpu')}],profile='finance',return_weighted=weighted)
    return out
