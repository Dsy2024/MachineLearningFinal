"""Time-causal, selector-only rolling decisions over a fixed model epoch."""
import copy
import numpy as np
import pandas as pd

STRATEGIES=['original','expanded','weighted_residual','strict','soft_blend']
CONFIGS={
    'adaptive_40_w40':dict(interval=40,window=40,mode='best'),
    'adaptive_20_w40':dict(interval=20,window=40,mode='best'),
    'adaptive_10_w40':dict(interval=10,window=40,mode='best'),
    'adaptive_20_w20':dict(interval=20,window=20,mode='best'),
    'adaptive_20_w60':dict(interval=20,window=60,mode='best'),
    'adaptive_20_w120':dict(interval=20,window=120,mode='best'),
    'adaptive_margin_20_w40':dict(interval=20,window=40,mode='margin',margin_se=1.),
    'adaptive_hysteresis_20_w40':dict(interval=20,window=40,mode='hysteresis',margin_se=1.,confirmations=2),
    'adaptive_conservative_20_w40':dict(interval=20,window=40,mode='conservative',margin_se=1.),
    'adaptive_regime_20_w60':dict(interval=20,window=60,mode='regime',minimum_regime_days=20),
}


def cutoff(date):
    t=pd.Timestamp(date)
    if t.tzinfo is not None:t=t.tz_convert('Asia/Taipei').tz_localize(None)
    return t.normalize().tz_localize('Asia/Taipei')+pd.Timedelta(hours=9)


def available_history(history,date,epoch):
    if history.empty:return history.copy()
    x=history.copy()
    dates=pd.to_datetime(x.date).dt.tz_localize(None).dt.normalize()
    release=pd.to_datetime(x.available_at,utc=True)
    mask=(dates<pd.Timestamp(date).tz_localize(None).normalize()) & release.lt(cutoff(date)) & x.epoch.eq(epoch)
    x=x.loc[mask].sort_values('date')
    if x.date.duplicated().any():raise ValueError('Duplicate historical candidate-performance date')
    columns=[s+'__score' for s in STRATEGIES]+[s+'__all_down' for s in STRATEGIES]+['market_return']
    if not np.isfinite(x[columns].to_numpy(float)).all():raise ValueError('Incomplete common candidate history')
    return x


def market_regime(known):
    """Known outcomes only. No target-day realized return or full-period cutpoint."""
    if len(known)<20:return 'unknown',None,None
    values=known.market_return.to_numpy(float)
    volatility=float(np.std(values[-20:],ddof=1))
    past=pd.Series(values[:-1]).rolling(20,min_periods=20).std().dropna()
    if past.empty:return 'unknown',volatility,None
    threshold=float(past.median())
    return ('high_vol' if volatility>threshold else 'low_vol'),volatility,threshold


def improvement_margin(delta,multiplier=1.):
    """Predefined multiplier; scale estimated only from legal validation deltas."""
    x=np.asarray(delta,float)
    blocks=[x[i:i+5].mean() for i in range(0,len(x),5)]
    if len(blocks)<2:return float('inf')
    return float(multiplier*np.std(blocks,ddof=1)/np.sqrt(len(blocks)))


class AdaptiveSelector:
    def __init__(self,config):
        self.config=copy.deepcopy(config)
        self.epoch=None
        self.strategy='original'
        self.pending=None
        self.confirmations=0
        self.last={}

    def decide(self,date,epoch,trading_index,history):
        previous=self.strategy
        epoch_reset=epoch!=self.epoch
        if epoch_reset:
            self.epoch=epoch;self.strategy='original';self.pending=None;self.confirmations=0;self.last={}
        known=available_history(history,date,epoch)
        regime,vol,threshold=market_regime(known)
        review=epoch_reset or trading_index % self.config['interval']==0
        if review:
            window=known.tail(self.config['window'])
            choice=dict(selection_date=str(pd.Timestamp(date).date()),validation_count=len(window),
                validation_start=str(window.date.min()) if len(window) else None,
                validation_end=str(window.date.max()) if len(window) else None,
                validation_available_at_max=str(pd.to_datetime(window.available_at,utc=True).max()) if len(window) else None,
                requested_window=self.config['window'],validation_scores={},validation_all_down={},
                selected_validation_score=None,margin=0.,advantage=0.,regime_used='pooled',
                reason='insufficient_history_original',selector_fallback=True)
            if len(window)<self.config['window']:
                self.strategy='original';self.pending=None;self.confirmations=0
            else:
                if self.config['mode']=='regime' and regime!='unknown':
                    same=window.loc[window.regime.eq(regime)]
                    if len(same)>=self.config['minimum_regime_days']:
                        window=same;choice['regime_used']=regime
                    else:choice['regime_used']='pooled_insufficient_matching_regime'
                means={s:float(window[s+'__score'].mean()) for s in STRATEGIES}
                downs={s:float(window[s+'__all_down'].mean()) for s in STRATEGIES}
                best=min(STRATEGIES,key=lambda s:(-means[s],downs[s],s!=self.strategy,STRATEGIES.index(s)))
                mode=self.config['mode']
                reference='original' if mode=='conservative' else self.strategy
                delta=window[best+'__score'].to_numpy()-window[reference+'__score'].to_numpy()
                margin=improvement_margin(delta,self.config.get('margin_se',1.)) if mode in ['margin','hysteresis','conservative'] else 0.
                advantage=float(delta.mean())
                if mode=='conservative':
                    self.strategy=best if best!='original' and advantage>margin+1e-12 else 'original'
                    reason='candidate_beats_original_margin' if self.strategy!='original' else 'conservative_original'
                elif mode in ['margin','hysteresis']:
                    if best==self.strategy:
                        self.pending=None;self.confirmations=0;reason='incumbent_best'
                    elif advantage<=margin+1e-12:
                        self.pending=None;self.confirmations=0;reason='hold_below_improvement_margin'
                    elif mode=='margin':
                        self.strategy=best;reason='switch_exceeds_margin'
                    else:
                        self.confirmations=self.confirmations+1 if self.pending==best else 1
                        self.pending=best
                        if self.confirmations>=self.config['confirmations']:
                            self.strategy=best;self.pending=None;self.confirmations=0;reason='switch_confirmed_hysteresis'
                        else:reason='hold_pending_hysteresis_confirmation'
                else:
                    self.strategy=best;reason='best_legal_validation_score'
                choice.update(validation_count=len(window),validation_scores=means,validation_all_down=downs,
                    selected_validation_score=means[self.strategy],margin=margin,advantage=advantage,reason=reason,
                    selector_fallback=self.strategy=='original')
            self.last=choice
        result=dict(self.last,date=str(pd.Timestamp(date).date()),epoch=epoch,review=review,epoch_reset=epoch_reset,
            previous_strategy=previous,selected_strategy=self.strategy,switched=self.strategy!=previous,
            scheduled_switch=bool(review and not epoch_reset and self.strategy!=previous),
            current_regime=regime,current_volatility=vol,regime_threshold=threshold,
            available_data_cutoff=str(cutoff(date)),known_performance_days=len(known),
            pending_strategy=self.pending,pending_confirmations=self.confirmations)
        if not review:result['reason']='hold_between_scheduled_reviews'
        return result
