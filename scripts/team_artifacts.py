"""Export/import a final model with matching inputs. No database or activation."""
import argparse
import json
from pathlib import Path
import sys

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from src.common import config
from src.artifacts.sharing import export_bundle,import_bundle


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--config',type=Path)
    sub=p.add_subparsers(dest='command',required=True)
    e=sub.add_parser('export');e.add_argument('--output',type=Path,required=True);e.add_argument('--metadata',type=Path,required=True)
    i=sub.add_parser('import');i.add_argument('--file',type=Path,required=True);i.add_argument('--sha256',required=True)
    args=p.parse_args();cfg=config(args.config)
    try:
        result=export_bundle(cfg,args.output,args.metadata) if args.command=='export' else import_bundle(cfg,args.file,args.sha256)
        print(json.dumps(result,ensure_ascii=False,indent=2));return 0
    except (ValueError,FileNotFoundError,FileExistsError,ModuleNotFoundError) as e:
        print('ERROR: '+str(e),file=sys.stderr);return 2


if __name__=='__main__': sys.exit(main())
