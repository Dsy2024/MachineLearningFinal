"""Actual provenance/causality invariants; fixtures are not market evidence."""
import copy
import hashlib
import json
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from pandas.testing import assert_frame_equal

from src.common import config,digest
from src.data.versions import VersionStore,field_states
from src.data.versioned import load_versioned,selected_template
from src.features.freshness import bounded_asof


@pytest.fixture
def vcfg(tmp_path):
    c=config()
    c.update(data_root=str(tmp_path/'data'),sources=[],artifacts=str(tmp_path/'artifacts'),
        info=str(tmp_path/'absent_info.json'),template=str(tmp_path/'absent_sample.csv'),
        reports=str(tmp_path/'reports'),submission_dir=str(tmp_path/'submissions'))
    Path(c['data_root']).mkdir()
    return c


def raw(value=42.):
    return pd.DataFrame({'date':['2026-11-16'],'etl:adj_open':[100.],'etl:adj_close':[101.],
        'etl:adj_high':[102.],'etl:adj_low':[99.],'RSI':[value],'MACD':[-1.],'y':[1.]})


def register(s,x,time,source='1000.csv',meta=None):
    s.register(x.to_csv(index=False).encode(),source,pd.Timestamp(time),metadata=meta)


def selected(s,time):
    return s.select(s.records(time),time,'1000')[0].iloc[0]


def test_missing_and_ambiguous_updates_cannot_cover_valid_same_day(vcfg):
    s=VersionStore(vcfg)
    register(s,raw(),'2026-11-17T00:05:00+08:00',meta={'observations':[{'date':'2026-11-16','column':'MACD','status':'valid'}]})
    newer=raw(-1.);newer.loc[0,['etl:adj_close','y']]=-1.
    register(s,newer,'2026-11-17T06:00:00+08:00')
    row=selected(s,'2026-11-17T08:00:00+08:00')
    assert row.RSI==42 and row['etl:adj_close']==101 and row.y==1 and row.MACD==-1
    history=s.lookup('1000','2026-11-16','MACD','2026-11-17T08:00:00+08:00')
    assert [x['validity'] for x in history]==['valid','ambiguous']
    assert all(x['version'] and x['source'] and x['imported_at'] for x in history)
    s.db.close()


def test_new_valid_value_and_future_download_and_future_data(vcfg):
    s=VersionStore(vcfg)
    register(s,raw(42),'2026-11-17T00:05:00+08:00')
    register(s,raw(48),'2026-11-17T08:30:00+08:00')
    assert selected(s,'2026-11-17T08:00:00+08:00').RSI==42
    assert selected(s,'2026-11-17T08:45:00+08:00').RSI==48
    future=raw(99);future['date']='2026-11-18'
    register(s,future,'2026-11-17T08:35:00+08:00')
    frame,_,_=s.select(s.records('2026-11-17T08:45:00+08:00'),'2026-11-17T08:45:00+08:00','1000')
    assert len(frame)==1 and frame.RSI.iloc[0]==48
    s.db.close()


def test_publication_time_cannot_precede_first_observation(vcfg):
    s=VersionStore(vcfg)
    meta={'observations':[{'date':'2026-11-16','column':'RSI','status':'valid','available_at':'2026-11-17T00:00:00+08:00'}]}
    register(s,raw(42),'2026-11-17T08:30:00+08:00',meta=meta)
    assert s.records('2026-11-17T08:00:00+08:00')==[]
    s.db.close()


def test_later_publication_flag_blocks_cell_until_available(vcfg):
    s=VersionStore(vcfg)
    register(s,raw(42),'2026-11-17T00:05:00+08:00')
    register(s,raw(48),'2026-11-17T06:00:00+08:00',meta={'observations':[{'date':'2026-11-16','column':'RSI','available_at':'2026-11-17T09:30:00+08:00'}]})
    assert selected(s,'2026-11-17T08:45:00+08:00').RSI==42
    assert selected(s,'2026-11-17T09:45:00+08:00').RSI==48
    s.db.close()


def test_negative_one_requires_domain_or_explicit_status():
    x=raw();x.date=pd.to_datetime(x.date)
    values,states,_=field_states(x,'market')
    assert states.MACD.iloc[0]=='ambiguous' and pd.isna(values.MACD.iloc[0])
    x['MACD__status']='valid'
    values,states,_=field_states(x,'market')
    assert values.MACD.iloc[0]==-1 and states.MACD.iloc[0]=='valid'
    x['etl:adj_open']=-1;x['etl:adj_open__status']='valid'
    values,states,_=field_states(x,'market')
    assert pd.isna(values['etl:adj_open'].iloc[0])


@pytest.mark.parametrize('variant',['A','B','C'])
def test_per_feature_carry_age_weekend_no_backfill_and_expiration(vcfg,variant):
    vcfg['feature_freshness'].update(variant=variant,max_age_trading_days={'technical':1})
    vcfg['feature_freshness']['max_age_overrides']={}
    dates=pd.to_datetime(['2026-11-13','2026-11-16','2026-11-17','2026-11-18','2026-11-19'])
    values=pd.DataFrame({'RSI_latest_valid':[45,42,np.nan,np.nan,99.],'other':[10,np.nan,20,np.nan,100.]})
    out=bounded_asof(dates,dates,values,0,'technical',vcfg,dates)
    if variant=='A': assert pd.isna(out.loc[2,'technical__RSI_latest_valid'])
    else:
        assert out.loc[2,'technical__RSI_latest_valid']==42
        assert out.loc[2,'technical__RSI_age_trading_days']==1
        assert out.loc[2,'technical__RSI_is_stale']==1
        assert out.loc[2,'technical__RSI_is_missing_today']==1
    assert pd.isna(out.loc[3,'technical__RSI_latest_valid'])
    assert out.loc[3,'technical__RSI_is_expired']==1
    assert out.loc[2,'technical__other']==20  # Columns carry independently.
    assert out.loc[4,'technical__RSI_latest_valid']==99


@pytest.mark.parametrize('col',['y','realized_return','target_return','actual_intraday_return','etl:adj_open','etl:adj_close'])
def test_never_forward_fill_target_or_actual_open_close(vcfg,col):
    dates=pd.to_datetime(['2026-11-13','2026-11-16'])
    with pytest.raises(ValueError,match='must never be forward filled'):
        bounded_asof(dates,dates,pd.DataFrame({col:[1,np.nan]}),0,'bad',vcfg,dates)


def test_zip_overwrite_dedup_snapshots_and_no_source_deleted(vcfg):
    root=Path(vcfg['data_root']);file=root/'data.zip'
    def write(value):
        with zipfile.ZipFile(file,'w') as z: z.writestr('nested/1000.csv',raw(value).to_csv(index=False))
    write(42);old=file.read_bytes();s=VersionStore(vcfg)
    s.scan('2026-11-17T00:05:00+08:00');old_snapshot,_=s.snapshot('2026-11-17T00:05:00+08:00')
    n=s.db.execute('SELECT count(*) FROM versions').fetchone()[0]
    s.scan('2026-11-17T00:06:00+08:00')
    assert s.db.execute('SELECT count(*) FROM versions').fetchone()[0]==n
    write(48);s.scan('2026-11-17T06:00:00+08:00')
    assert file.exists() and (s.objects/hashlib.sha256(old).hexdigest()).read_bytes()==old
    assert s.db.execute('SELECT count(*) FROM archives').fetchone()[0]==2
    snapshot=json.loads((s.root/'snapshots'/f'{old_snapshot}.json').read_text())
    records=[r for r in s.records('2026-11-17T08:00:00+08:00') if r['version'] in snapshot['versions']]
    oldrow=s.select(records,snapshot['as_of'],'1000')[0].iloc[0]
    assert oldrow.RSI==42 and selected(s,'2026-11-17T08:00:00+08:00').RSI==48
    s.db.close()


def create_universe(c):
    root=Path(c['data_root'])/'nested';root.mkdir(parents=True,exist_ok=True)
    ids=[str(1000+i) for i in range(100)]
    (root/'info.json').write_text(json.dumps({'Top50@Y':ids[:50],'Top100@Y':ids}))
    pd.DataFrame({'id':ids[:50][::-1],'2026-11-17':0}).to_csv(root/'sample_submission.csv',index=False)
    for stock in ids:
        x=pd.concat([raw(45),raw(42),raw(-1)],ignore_index=True)
        x['date']=['2026-11-13','2026-11-16','2026-11-17']
        x.loc[2,['etl:adj_open','etl:adj_close','etl:adj_high','etl:adj_low','y']]=-1
        x.to_csv(root/f'{stock}.csv',index=False)
    return ids


def test_100_stock_merge_50_template_label_not_carried_and_snapshot_reproducible(vcfg):
    ids=create_universe(vcfg)
    stocks,_,audit,info=load_versioned(vcfg)
    assert len(stocks)==100 and len(info['Top50@Y'])==50
    assert pd.isna(stocks['1000'].iloc[-1].y) and pd.isna(stocks['1000'].iloc[-1].realized_return)
    fixed=copy.deepcopy(vcfg);fixed['_snapshot_id']=audit['snapshot_id']
    template,_=selected_template(fixed,'2026-11-17')
    assert template.id.tolist()==ids[:50][::-1]
    file=Path(vcfg['data_root'])/'new_1000.csv'
    # Recognized stock-name adapter is numeric prefix, not arbitrary guessing.
    file=Path(vcfg['data_root'])/'1000_update.csv';raw(99).to_csv(file,index=False)
    load_versioned(vcfg)
    replay,_,audit2,_=load_versioned(fixed)
    for stock in ids: assert_frame_equal(stocks[stock],replay[stock])
    assert audit['fingerprint']==audit2['fingerprint'] and file.exists()


def test_calendar_guard_prevents_months_of_carry_when_market_calendar_stalls(vcfg):
    dates=pd.to_datetime(['2026-01-02','2026-05-01'])
    result=bounded_asof(dates,dates,pd.DataFrame({'RSI_latest_valid':[42,np.nan]}),0,'technical',vcfg,dates)
    assert pd.isna(result.loc[1,'technical__RSI_latest_valid'])
    assert result.loc[1,'technical__RSI_is_expired']==1


def test_daily_full_pipeline_replays_50_predictions_without_training(vcfg,monkeypatch,tmp_path):
    import joblib
    from src.data import versions,versioned
    from src.features import replay,pipeline as features
    from src.submission import pipeline as submission
    from src.models import registry
    from src.common import ROOT,json_write
    from src.features.pipeline import cached
    # Test a controlled pre-open clock on any machine/date.
    real_timestamp=versions.timestamp
    today=real_timestamp().tz_convert('Asia/Taipei').normalize()
    fixed_now=(today+pd.Timedelta(hours=1)).tz_convert('UTC')
    def clock(value=None): return fixed_now if value is None else real_timestamp(value)
    monkeypatch.setattr(versions,'timestamp',clock)
    monkeypatch.setattr(versioned,'timestamp',clock)
    monkeypatch.setattr(replay,'timestamp',clock)
    ids=create_universe(vcfg)
    root=Path(vcfg['data_root'])/'nested'
    day=str(today.date())
    pd.DataFrame({'id':ids[:50][::-1],day:0}).to_csv(root/'sample_submission.csv',index=False)
    for file in root.glob('[0-9]*.csv'):
        x=pd.read_csv(file)
        x['date']=[str((today-pd.Timedelta(days=n)).date()) for n in [4,1,0]]
        x.to_csv(file,index=False)
    _,_,audit,_=load_versioned(vcfg)
    vcfg['_snapshot_id']=audit['snapshot_id']
    matrix,_,_=cached(vcfg,day)
    today_rows=matrix.loc[matrix.date==today.tz_localize(None)]
    assert today_rows.y.isna().all() and today_rows.realized_return.isna().all()
    tr=matrix.loc[(matrix.date<today.tz_localize(None)) & matrix.label_available_date.le(today.tz_localize(None))]
    names=['technical__RSI_latest_valid','price__intraday']
    model=registry.fit(registry.make_model('ridge',names,vcfg),'ridge',tr,names)
    folder=Path(vcfg['artifacts'])/'models';folder.mkdir()
    model_file=folder/'fixture.joblib'
    bundle=dict(availability=vcfg['availability'],windows=vcfg['windows'],feature_freshness=vcfg['feature_freshness'],
        version_code_sha256=submission.version_code_hash(vcfg),feature_code_sha256=digest(features.__file__),
        data_code_sha256=digest(__import__('src.data.pipeline',fromlist=['']).__file__),model_code_sha256=digest(registry.__file__),
        lock_sha256=digest(ROOT/'uv.lock'),trained_for=day,label_cutoff=day,training_start=day,training_end=str((today-pd.Timedelta(days=1)).date()),
        top100=ids,features=names,models={'ridge':model},choice='ridge',version='synthetic-test-only',calibration={})
    joblib.dump(bundle,model_file);json_write(folder/'current.json',dict(file=model_file.name,version=bundle['version'],sha256=digest(model_file)))
    def forbidden(*args,**kwargs): raise AssertionError('Inference must never fit')
    monkeypatch.setattr(submission,'fit',forbidden)
    one=submission.predict(vcfg,day);sha=digest(one)
    two=submission.predict(vcfg,day)
    assert digest(two)==sha
    out=pd.read_csv(two,dtype=str)
    assert out.id.tolist()==ids[:50][::-1] and out.iloc[:,1].isin(['0','1']).all()
    metadata=json.loads(two.with_suffix('.json').read_text())
    assert metadata['input_snapshot_id']==audit['snapshot_id']
    assert metadata['model_sha256']==digest(model_file)
    freshness=pd.read_csv(Path(metadata['snapshot'])/'feature_freshness.csv')
    rsi=freshness.loc[freshness.feature=='technical__RSI_latest_valid']
    assert rsi.latest_valid.eq(42).all() and rsi.age_trading_days.eq(1).all()
    assert len(rsi)==50
    unsafe=copy.deepcopy(vcfg);unsafe['submission_dir']=vcfg['data_root']
    with pytest.raises(ValueError,match='outside the raw input'):
        submission.predict(unsafe,day)
    assert not (Path(vcfg['data_root'])/f'submission_{day}.csv').exists()
    assert list(root.glob('[0-9]*.csv')) and len(list(root.glob('[0-9]*.csv')))==100


def test_first_daily_scan_includes_new_files_in_same_invocation(vcfg,monkeypatch):
    from src.data import versions,versioned
    from src.submission.pipeline import freeze_inputs
    create_universe(vcfg)
    original=versions.timestamp
    count=[0]
    def clock(value=None):
        if value is not None: return original(value)
        count[0]+=1
        return original('2026-11-17T01:00:00+08:00')+pd.Timedelta(microseconds=count[0])
    monkeypatch.setattr(versions,'timestamp',clock);monkeypatch.setattr(versioned,'timestamp',clock)
    fixed=freeze_inputs(vcfg,'2026-11-17')
    stocks,_,audit,_=load_versioned(fixed)
    assert len(stocks)==100 and stocks['1000'].iloc[1].RSI==42
    assert all(pd.Timestamp(r['imported_at'])<=pd.Timestamp(audit['as_of']) for r in audit['files'])


def test_no_output_when_first_scan_reaches_deadline(vcfg,monkeypatch):
    from src.data import versions,versioned
    from src.submission.pipeline import freeze_inputs
    create_universe(vcfg)
    original=versions.timestamp;count=[0]
    def clock(value=None):
        if value is not None: return original(value)
        count[0]+=1
        return original('2026-11-17T08:59:59+08:00')+pd.Timedelta(seconds=count[0]-1)
    monkeypatch.setattr(versions,'timestamp',clock);monkeypatch.setattr(versioned,'timestamp',clock)
    with pytest.raises((ValueError,FileNotFoundError)):
        freeze_inputs(vcfg,'2026-11-17')
    assert not Path(vcfg['submission_dir']).exists()


def test_recent_output_optimization_matches_full_causal_features(vcfg):
    from src.features.pipeline import build,columns
    from src.data.pipeline import clean_stock
    days=pd.bdate_range('2025-01-01',periods=220)
    stocks={}
    for j,stock in enumerate(['a','b']):
        close=100+j+np.sin(np.arange(220)/7)+np.arange(220)*.1
        x=pd.DataFrame({'date':days,'etl:adj_open':close-.2,'etl:adj_close':close,'etl:adj_high':close+1,'etl:adj_low':close-1,'y':1.,'RSI':40+np.sin(np.arange(220))})
        stocks[stock]=clean_stock(x)
    glob=pd.DataFrame({'date':days,'^IXIC':10000+np.arange(220)})
    full=build(stocks,glob,vcfg,days[-1])
    recent_cfg=copy.deepcopy(vcfg);recent_cfg['_build_recent_only']=True
    recent=build(stocks,glob,recent_cfg,days[-1])
    names=['date','stock_id']+columns(full)
    assert_frame_equal(full.loc[full.date==days[-1],names].reset_index(drop=True),recent.loc[recent.date==days[-1],names].reset_index(drop=True))


def test_inconsistent_new_bar_cannot_replace_valid_old_prices(vcfg):
    s=VersionStore(vcfg)
    register(s,raw(42),'2026-11-17T00:05:00+08:00')
    bad=raw(48);bad['etl:adj_close']=500  # Above the same version's high.
    register(s,bad,'2026-11-17T06:00:00+08:00')
    row=selected(s,'2026-11-17T08:00:00+08:00')
    assert row['etl:adj_close']==101 and row.RSI==48  # Independent non-price field updates.
    history=s.lookup('1000','2026-11-16','etl:adj_close','2026-11-17T08:00:00+08:00')
    assert history[-1]['selection_status']=='invalid_bar' and not history[-1]['eligible_at_snapshot']
    s.db.close()


def test_observed_global_can_update_today_but_taiwan_outcomes_are_lagged(vcfg):
    from src.features.pipeline import build
    from src.data.pipeline import clean_stock
    x=pd.concat([raw(45),raw(42),raw(-1)],ignore_index=True)
    x['date']=pd.to_datetime(['2026-11-13','2026-11-16','2026-11-17'])
    x.loc[2,['etl:adj_open','etl:adj_close','etl:adj_high','etl:adj_low','y']]=-1
    stocks={'1000':clean_stock(x)}
    glob=pd.DataFrame({'date':pd.to_datetime(['2026-11-16','2026-11-17']),'^IXIC':[14000.,15000.],'^TWII':[20000.,999999.],'TX_OI':[100.,999999.]})
    c=copy.deepcopy(vcfg);c['_observed_replay']=True
    out=build(stocks,glob,c,'2026-11-17')
    row=out.loc[out.date==pd.Timestamp('2026-11-17')].iloc[0]
    assert row['global__^TWII__level']==20000 and row['global__TX_OI__level']==100
    assert row['global__^IXIC__level']==15000
    assert row['global__^IXIC__level_age_trading_days']==0
    assert row['global__^IXIC__level_is_missing_today']==0
    assert row['price__source_date']<row.date
    assert pd.isna(row.y) and pd.isna(row.realized_return)


def test_market_placeholder_day_does_not_break_rolling_feature_windows(vcfg):
    from src.features.pipeline import build,columns
    from src.data.pipeline import clean_stock
    dates=pd.bdate_range('2026-01-01',periods=90)
    close=100+np.arange(90)*.1
    x=pd.DataFrame({'date':dates,'etl:adj_open':close-.1,'etl:adj_close':close,'etl:adj_high':close+1,'etl:adj_low':close-1,'y':1.,'price:成交股數':1000+np.arange(90)})
    # A day with no valid bars for any constituent is not an observed market
    # session. Its raw placeholders remain stored, but do not enter rolling N.
    holiday=dates[65]
    x.loc[x.date==holiday,x.columns.difference(['date'])]=-1
    a=clean_stock(x)
    glob=pd.DataFrame({'date':dates,'^TWII':10000+np.arange(90)})
    glob.loc[glob.date==holiday,'^TWII']=np.nan
    one=build({'a':a},glob,vcfg,dates[-1])
    two=build({'a':a.loc[a.date!=holiday].copy()},glob.loc[glob.date!=holiday].copy(),vcfg,dates[-1])
    names=['date','stock_id']+columns(one)
    assert_frame_equal(one.loc[one.date==dates[-1],names].reset_index(drop=True),two.loc[two.date==dates[-1],names].reset_index(drop=True))
    assert one.loc[one.date==dates[-1],'volume__成交股數_surprise_20'].notna().all()


def test_zip_dedup_does_not_hide_a_new_validity_rule_version(vcfg):
    file=Path(vcfg['data_root'])/'data.zip'
    with zipfile.ZipFile(file,'w') as z: z.writestr('1000.csv',raw().to_csv(index=False))
    s=VersionStore(vcfg);s.scan('2026-11-17T00:05:00+08:00')
    assert pd.isna(selected(s,'2026-11-17T01:00:00+08:00').MACD)
    s.cfg['version_store']['field_rules']={'MACD':{'negative_one':'valid'}}
    s.scan('2026-11-17T06:00:00+08:00')
    assert pd.isna(selected(s,'2026-11-17T01:00:00+08:00').MACD)
    assert selected(s,'2026-11-17T08:00:00+08:00').MACD==-1
    n=s.db.execute('SELECT count(*) FROM versions').fetchone()[0]
    (file.parent/'same_again.zip').write_bytes(file.read_bytes())
    s.scan('2026-11-17T08:30:00+08:00')
    assert s.db.execute('SELECT count(*) FROM versions').fetchone()[0]==n
    assert s.db.execute('SELECT count(*) FROM archive_locations').fetchone()[0]==2
    s.db.close()
