"""Independent CPU-friendly Phase 3 command line."""
import argparse
import importlib.metadata
import json
import time
import shutil
import traceback
import resource
import sys
from pathlib import Path
from datetime import datetime
from zoneinfo import ZoneInfo
import psutil
from threadpoolctl import threadpool_limits
from src.common import ROOT,digest,json_write
from src.statistical_research.core import Data,load_config,protected_files,verify_protected,resolve


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config',default=str(ROOT/'configs/statistical_research.json'))
    parser.add_argument('--stage',default='all',choices=['A','B','C','D','E','F','G','all'])
    args=parser.parse_args();cfg=load_config(args.config);root=resolve(cfg['reports']);root.mkdir(parents=True,exist_ok=True)
    meta_file=root/'experiment_metadata.json'
    if meta_file.exists():
        metadata=json.loads(meta_file.read_text());before=metadata['production_hashes']
        location_keys={'_config_file','reports','artifacts','data_root'}
        if {k:v for k,v in metadata['research_config'].items() if k not in location_keys}!={k:v for k,v in cfg.items() if k not in location_keys}:raise ValueError('Research config changed: use a new experiment_id/report directory')
    else:
        before=protected_files()
        metadata=dict(created_at=datetime.now(ZoneInfo('Asia/Taipei')).isoformat(),research_config=cfg,production_hashes=before,
            versions={p:importlib.metadata.version(p) for p in ['numpy','pandas','scikit-learn','statsmodels','arch','lightgbm','xgboost','scipy']},
            cpu_count=psutil.cpu_count(),total_ram_bytes=psutil.virtual_memory().total,
            inference='Exposed historical outer folds are development diagnostics, never an independent final test.',
            universe_limitation='Current fixed Top50/Top100 membership; historical constituent lists unavailable, survivorship bias not identified.',stages={})
        json_write(meta_file,metadata)
    verify_protected(before)
    stages=['A','B','C','D','E','F','G'] if args.stage=='all' else [args.stage]
    with threadpool_limits(limits=cfg['n_jobs']):
        data=Data(cfg)
        from src.statistical_research.safety import audit
        audit(data)
        for stage in stages:
            started=time.perf_counter();record=dict(stage=stage,started_at=datetime.now(ZoneInfo('Asia/Taipei')).isoformat())
            sources=list((ROOT/'src/statistical_research').glob('*.py'))
            code=__import__('hashlib').sha256(''.join(digest(p) for p in sorted(sources)).encode()).hexdigest()
            archive=root/'runtime_source'/code
            for source in sources:
                target=archive/source.name;target.parent.mkdir(parents=True,exist_ok=True)
                if not target.exists():shutil.copyfile(source,target)
            try:
                if stage=='A':
                    from src.statistical_research.eda import run
                    result=run(data)
                elif stage=='B':
                    from src.statistical_research.features import run
                    result=run(data)
                elif stage=='C':
                    from src.statistical_research.validation import feature_sets
                    result=feature_sets(data)
                elif stage in ['D','E','F']:
                    from src.statistical_research.validation import run
                    result=run(data,stage)
                else:
                    from src.statistical_research.report import run
                    result=run(data)
                record.update(status='complete',details=result)
                metadata['stages'][stage]=record
            except BaseException as e:
                record.update(status='interrupted' if isinstance(e,KeyboardInterrupt) else 'failed',error=repr(e),traceback=traceback.format_exc())
                metadata['stages'][stage]=record;raise
            finally:
                peak=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*(1 if sys.platform=='darwin' else 1024)
                record.update(seconds=time.perf_counter()-started,code_sha256=code,rss_bytes=psutil.Process().memory_info().rss,process_peak_rss_bytes=peak)
                verify_protected(before);json_write(meta_file,metadata)
                with (root/'runtime_events.jsonl').open('a') as f:f.write(json.dumps(record,default=str)+'\n')
                import pandas as pd
                runtime=pd.read_json(root/'runtime_events.jsonl',lines=True).drop(columns=['details','traceback'],errors='ignore')
                runtime['status']=runtime['status'].fillna('interrupted_without_completion_marker')
                runtime.to_csv(root/'runtime_summary.csv',index=False)
            print('STAGE '+stage+' '+record['status']+' '+str(round(record['seconds'],1))+'s',flush=True)
    return 0


if __name__=='__main__':raise SystemExit(main())
