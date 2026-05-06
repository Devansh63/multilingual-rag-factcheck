import json
import argparse
from collections import defaultdict, Counter

import numpy as np
from sklearn.metrics import f1_score, confusion_matrix

from constants import XFACT_LABEL2IDX, XFACT_IDX2LABEL

parser = argparse.ArgumentParser()
parser.add_argument('--test_path', required=True)
parser.add_argument('--pred_path', default='../outputs/test_pred.json')
args = parser.parse_args()

label2idx = XFACT_LABEL2IDX
idx2label = XFACT_IDX2LABEL

with open(args.pred_path, 'r') as f:
    pred_data = json.load(f)
preds = pred_data['output']

# Read line-by-line to avoid embedded-tab issues
rows = []
with open(args.test_path, 'r', encoding='utf-8') as f:
    header = None
    for i, line in enumerate(f):
        parts = line.rstrip('\n').split('\t')
        if i == 0:
            header = parts
            continue
        if len(parts) < len(header):
            continue
        rows.append(dict(zip(header, parts)))

assert len(preds) == len(rows), f"Mismatch: {len(preds)} preds vs {len(rows)} rows"

gold_labels = []
for row in rows:
    gold_labels.append(label2idx.get(row['label'], -1))

# filter out any unknown labels
valid = [(p, g) for p, g in zip(preds, gold_labels) if g != -1]
preds_clean = [v[0] for v in valid]
gold_clean = [v[1] for v in valid]

# Per-label precision, recall, F1
from sklearn.metrics import classification_report
label_names = [idx2label[i] for i in sorted(idx2label.keys())]
report = classification_report(
    gold_clean, preds_clean,
    target_names=label_names,
    zero_division=0,
    digits=4,
)
print("Per-label classification report:")
print(report)

# Confusion matrix - what does the model predict instead?
print("Confusion matrix (rows=gold, cols=predicted):")
cm = confusion_matrix(gold_clean, preds_clean)
header_str = f"{'':>20}" + "".join(f"{n[:8]:>10}" for n in label_names)
print(header_str)
for i, row in enumerate(cm):
    row_str = f"{label_names[i]:>20}" + "".join(f"{v:>10}" for v in row)
    print(row_str)

# Prediction distribution vs gold distribution
print("\nPrediction distribution vs gold distribution:")
pred_counts = Counter(preds_clean)
gold_counts = Counter(gold_clean)
print(f"{'Label':>20}  {'Gold':>8}  {'Predicted':>10}")
for idx in sorted(idx2label.keys()):
    name = idx2label[idx]
    print(f"{name:>20}  {gold_counts.get(idx,0):>8}  {pred_counts.get(idx,0):>10}")
