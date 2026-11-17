"""Phase 2 research and daily prediction command line."""
import argparse
import zipfile
import sys
from pathlib import Path

from src.common import config, path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', type=Path, help='JSON configuration (default configs/default.json)')
    sub = parser.add_subparsers(dest='command', required=True)
    for command in ['inspect-data', 'build-features', 'backtest', 'research', 'score-study', 'freshness-study', 'ingest-data']:
        sub.add_parser(command)
    for command in ['train', 'predict', 'run-daily', 'validate-submission', 'monitor']:
        p = sub.add_parser(command)
        p.add_argument('--date', required=True, help='Prediction date YYYY-MM-DD in Asia/Taipei')
        if command in ['predict','run-daily']:
            p.add_argument('--snapshot',help='Replay an immutable pre-deadline input snapshot')
        if command == 'validate-submission':
            p.add_argument('--file', type=Path)
    p=sub.add_parser('value-history')
    p.add_argument('--stock',required=True)
    p.add_argument('--date',required=True)
    p.add_argument('--field',required=True)
    args = parser.parse_args()
    cfg = config(args.config)
    try:
        if args.command == 'ingest-data':
            from src.data.versions import VersionStore
            s=VersionStore(cfg)
            try:
                now=s.scan(); key,records=s.snapshot(now)
                print(dict(snapshot_id=key,versions=len(records),as_of=now.isoformat()))
            finally: s.db.close()
        elif args.command == 'value-history':
            import json
            from src.data.versions import VersionStore
            s=VersionStore(cfg)
            try:
                now=s.scan()
                print(json.dumps(s.lookup(args.stock,args.date,args.field,now),ensure_ascii=False,indent=2))
            finally: s.db.close()
        elif args.command == 'freshness-study':
            from src.validation.freshness import run
            run(cfg)
        elif args.command == 'inspect-data':
            from src.data.pipeline import inspect
            inspect(cfg)
        elif args.command == 'build-features':
            from src.features.pipeline import build_command
            build_command(cfg)
        elif args.command == 'backtest':
            from src.validation.backtest import run
            run(cfg)
        elif args.command == 'score-study':
            from src.validation.score_study import run
            run(cfg)
        elif args.command == 'research':
            from src.validation.research import run
            run(cfg)
        elif args.command == 'train':
            from src.submission.pipeline import train
            train(cfg, args.date)
        elif args.command in ['predict', 'run-daily']:
            from src.submission.pipeline import predict
            # Loading features automatically imports new content-addressed ZIPs;
            # daily inference never triggers model fitting.
            if args.snapshot: cfg['_snapshot_id']=args.snapshot
            predict(cfg, args.date)
        elif args.command == 'validate-submission':
            from src.submission.pipeline import validate
            file = args.file or path(cfg, 'submission_dir')/f'submission_{args.date}.csv'
            print(validate(file, cfg, args.date))
        elif args.command == 'monitor':
            from src.monitoring.drift import run
            run(cfg, args.date)
    except (ValueError, FileNotFoundError, KeyError, zipfile.BadZipFile) as e:
        print(f'ERROR: {e}', file=sys.stderr)
        return 2
    return 0


if __name__ == '__main__':
    sys.exit(main())
