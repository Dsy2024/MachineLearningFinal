"""Score immutable saved directions against a separate local outcome release."""
import argparse
import json
from pathlib import Path
import sys
from datetime import datetime, timezone

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import numpy as np
import pandas as pd
from src.common import digest
from src.data.pipeline import clean_stock


def run(predictions, market, date, output):
    original_sha = digest(predictions)
    pred = pd.read_csv(predictions, dtype={'stock_id': str})
    if len(pred) != 50 or pred.stock_id.duplicated().any() or not pred.prediction.isin([0, 1]).all():
        raise ValueError('Expected 50 unique stocks with binary saved predictions')
    if not pd.to_datetime(pred.date).eq(pd.Timestamp(date)).all():
        raise ValueError('Saved prediction date mismatch')
    records, sources = [], []
    for stock in pred.stock_id:
        file = market / (stock + '.csv')
        raw = pd.read_csv(file)
        if raw.date.eq(date).sum() != 1:
            raise ValueError('Missing or duplicate outcome date: ' + stock)
        raw['date'] = pd.to_datetime(raw.date)
        cleaned = clean_stock(raw)
        row = cleaned.loc[cleaned.date.eq(pd.Timestamp(date))].iloc[0]
        if not np.isfinite(row.realized_return):
            raise ValueError('Invalid outcome OHLC: ' + stock)
        label = row.y if pd.notna(row.y) else None
        records.append(dict(stock_id=stock, adjusted_open=float(row['etl:adj_open']),
            adjusted_close=float(row['etl:adj_close']), realized_return=float(row.realized_return),
            ground_truth=int(row.realized_return > 0), provided_y=label))
        sources.append(dict(file=str(file), sha256=digest(file)))
    # Ignore old placeholder actuals; predictions and raw signals stay untouched.
    pred = pred.drop(columns=['adjusted_open', 'adjusted_close', 'realized_return'], errors='ignore')
    result = pred.merge(pd.DataFrame(records), on='stock_id', validate='one_to_one')
    result['correct'] = result.prediction.eq(result.ground_truth)
    result['score_contribution'] = (2 * result.prediction - 1) * result.realized_return
    labels = result.provided_y.notna()
    summary = dict(date=date, stocks=len(result), prediction_up=int(result.prediction.sum()),
        prediction_down=int(result.prediction.eq(0).sum()), actual_up=int(result.ground_truth.sum()),
        actual_down=int(result.ground_truth.eq(0).sum()), actual_flat=int(result.realized_return.eq(0).sum()),
        correct=int(result.correct.sum()), accuracy=float(result.correct.mean()),
        official_score=float(result.score_contribution.mean()),
        all_down_score=float(-result.realized_return.mean()), all_up_score=float(result.realized_return.mean()),
        provided_label_count=int(labels.sum()),
        provided_label_mismatches=int(result.loc[labels, 'provided_y'].ne(result.loc[labels, 'ground_truth']).sum()),
        confusion_matrix=pd.crosstab(result.ground_truth, result.prediction).to_dict(),
        saved_predictions=str(predictions), saved_predictions_sha256=original_sha,
        outcome_sources=sources, retrospective=True,
        caveat='Evaluates previously saved retrospective predictions; not prospective evidence or confirmation of official platform grades.')
    output.mkdir(parents=True, exist_ok=False)
    result.to_csv(output / 'stock_comparison.csv', index=False)
    (output / 'summary.json').write_text(json.dumps(summary, ensure_ascii=False, indent=2) + '\n')
    text = f'''# JointA {date}：保存的預測與 ground truth

原預測：`{predictions.relative_to(ROOT)}`，未重新預測或修改。
實際行情：`{market.relative_to(ROOT)}`，以 adjusted close / adjusted open − 1 計算報酬，報酬 > 0 為 Up，否則為 Down。

| 指標 | 結果 |
| --- | --- |
| 預測 Up / Down | {summary['prediction_up']} / {summary['prediction_down']} |
| 實際 Up / Down（含平盤） | {summary['actual_up']} / {summary['actual_down']} |
| 正確 / 總數 | {summary['correct']} / {summary['stocks']} |
| Accuracy | {summary['accuracy']:.2%} |
| Official Score | {summary['official_score']:.10f} |
| 全 Down 對照 Score | {summary['all_down_score']:.10f} |
| 全 Up 對照 Score | {summary['all_up_score']:.10f} |
| 提供的 y 與報酬方向不一致數 | {summary['provided_label_mismatches']} |

逐股 raw score、預測、ground truth、報酬與得分貢獻見 `stock_comparison.csv`；來源 SHA-256 見 `summary.json`。

這是對先前保存的 retrospective replay 評分，不是 prospective evaluation，也不是官方平台回傳的成績。先前 11/18 replay 的 JointA 觸發 fallback，使用當日 cutoff refit 的原版 ElasticNet。
'''
    (output / 'REPORT.md').write_text(text)
    if digest(predictions) != original_sha:
        raise ValueError('Saved predictions changed')
    print(json.dumps({k: v for k, v in summary.items() if k != 'outcome_sources'}, ensure_ascii=False, indent=2))
    print('OUTPUT', output)


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--predictions', type=Path, required=True)
    p.add_argument('--market', type=Path, required=True)
    p.add_argument('--date', required=True)
    a = p.parse_args()
    stamp = datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S%fZ')
    run(a.predictions.resolve(), a.market.resolve(), a.date,
        ROOT / 'reports/saved_prediction_evaluation' / (a.date + '_' + stamp))
