"""Evaluate an exported three-state prediction CSV against a fixed reference CSV."""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, roc_auc_score

ID = 'analysis_active_moiety_id'


def evaluate(predictions, reference):
    pred = pd.read_csv(predictions, float_precision='round_trip')
    ref = pd.read_csv(reference)
    if not pred[ID].is_unique or not ref[ID].is_unique:
        raise ValueError('Duplicate drug identities')
    if set(pred[ID]) != set(ref[ID]):
        raise ValueError('Predictions must cover exactly the reference drug identities')
    pred = pred.set_index(ID).loc[ref[ID]]
    p = pred[['p0', 'p1', 'p2']].to_numpy(float)
    if not np.isfinite(p).all() or (p < 0).any() or (p > 1).any() or not np.allclose(p.sum(axis=1), 1, rtol=0, atol=1e-10):
        raise ValueError('Expected finite nonnegative probabilities summing to one')
    y = ref.state.to_numpy(int)
    if set(y) != {0, 1, 2}:
        raise ValueError('Reference must contain all three concern states')
    cumulative = np.cumsum(p, axis=1)[:, :2]
    truth = y[:, None] <= np.arange(2)[None, :]
    rps = float(np.square(cumulative - truth).mean())
    score = pred['ranking_score'].to_numpy(float) if 'ranking_score' in pred else p[:, 2]
    if not np.isfinite(score).all():
        raise ValueError('Nonfinite ranking score')
    order = np.lexsort((ref[ID].astype(str).to_numpy(), -score))
    hits = (y[order] == 2).astype(int)
    half = int(np.ceil((y == 2).sum() / 2))
    any_p = p[:, 1:].sum(axis=1)
    mask = y >= 1
    conditional = p[mask, 2] / np.maximum(any_p[mask], 1e-15)
    return {
        'n': len(y), 'established_concern_n': int((y == 2).sum()),
        'rps': rps, 'any_concern_auroc': float(roc_auc_score(y >= 1, any_p)),
        'conditional_established_auroc': float(roc_auc_score(y[mask] == 2, conditional)),
        'any_concern_average_precision': float(average_precision_score(y >= 1, any_p)),
        'conditional_established_average_precision': float(average_precision_score(y[mask] == 2, conditional)),
        'hits_at_10': int(hits[:10].sum()), 'hits_at_20': int(hits[:20].sum()),
        'hits_at_40': int(hits[:40].sum()),
        'reviews_for_half_established': int(np.flatnonzero(hits.cumsum() >= half)[0] + 1),
        'ranking': 'supplied ranking_score' if 'ranking_score' in pred else 'p2',
    }


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--predictions', type=Path, required=True)
    parser.add_argument('--reference', type=Path, required=True)
    args = parser.parse_args()
    print(json.dumps(evaluate(args.predictions, args.reference), indent=2))
