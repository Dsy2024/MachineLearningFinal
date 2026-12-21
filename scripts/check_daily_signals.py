"""Quick read-only audit of saved daily outputs; never retrains or rewrites CSVs."""
import argparse
import json
from datetime import datetime
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.monitoring.prediction_diagnostics import run

if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--date', required=True)
    p.add_argument('--metadata', type=Path)
    p.add_argument('--output', type=Path)
    p.add_argument('--history', type=Path, help='Matching pipeline OOS predictions; optional')
    a = p.parse_args()
    metadata = a.metadata or ROOT/'submissions'/f'submission_{a.date}.json'
    output = a.output or ROOT/'reports/diagnostics'/a.date/f'check_{datetime.now():%Y%m%dT%H%M%S%f}'
    try:
        if json.loads(metadata.read_text())['prediction_date'] != a.date:
            raise ValueError('Requested date differs from saved metadata date')
        summary = run(metadata, output, a.history)
        print(f'Diagnostics: {output}')
        if not summary['current_pointer_matches_submission']:
            print('NOTICE: current.json differs from this submission; audit used its exact recorded model, not the current pointer.')
        if summary['all_same_class']:
            print('NOTICE: all 50 signals have the same direction; inspect raw margins and drift. No predictions changed.')
        sys.exit(0 if summary['passed'] else 2)
    except (ValueError, FileNotFoundError) as e:
        print(f'ERROR: {e}', file=sys.stderr)
        sys.exit(2)
