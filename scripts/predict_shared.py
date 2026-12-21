"""Run the shared final model on its fixed input; no version_store or train required."""
import argparse
import json
from pathlib import Path
import sys

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from src.artifacts.inference import predict_shared

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--release',type=Path,required=True)
    p.add_argument('--date',required=True)
    p.add_argument('--output',type=Path,required=True)
    p.add_argument('--snapshot',help='Run directory name, needed when multiple matching inputs exist')
    a=p.parse_args()
    try:
        print(json.dumps(predict_shared(a.release,a.date,a.output,a.snapshot),ensure_ascii=False,indent=2))
    except (ValueError,FileNotFoundError,FileExistsError) as e:
        print('ERROR: '+str(e),file=sys.stderr);sys.exit(2)
