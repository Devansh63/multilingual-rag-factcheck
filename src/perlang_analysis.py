import json
import argparse
from collections import defaultdict

from sklearn.metrics import f1_score

from constants import XFACT_LABEL2IDX

parser = argparse.ArgumentParser()
parser.add_argument('--test_path', required=True)
parser.add_argument('--pred_path', default='../outputs/test_pred.json')
args = parser.parse_args()

with open(args.pred_path, 'r') as f:
    pred_data = json.load(f)
preds = pred_data['output']

# Read line-by-line to avoid pandas choking on embedded tabs in claim text
label2idx = XFACT_LABEL2IDX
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

by_lang = defaultdict(lambda: {'preds': [], 'labels': []})
for pred, row in zip(preds, rows):
    lang = row['language']
    label = label2idx.get(row['label'], -1)
    if label == -1:
        continue
    by_lang[lang]['preds'].append(pred)
    by_lang[lang]['labels'].append(label)

print(f"\nPer-language Macro-F1  (sorted by claim count)\n")
print(f"{'Lang':>6}  {'Claims':>7}  {'Macro-F1':>10}")
print("-" * 30)

overall_preds, overall_labels = [], []
lang_results = []
for lang, data in by_lang.items():
    p = data['preds']
    l = data['labels']
    overall_preds.extend(p)
    overall_labels.extend(l)
    f1 = f1_score(l, p, average='macro', zero_division=0)
    lang_results.append((lang, len(p), f1))

for lang, count, f1 in sorted(lang_results, key=lambda x: -x[1]):
    print(f"{lang:>6}  {count:>7}  {f1:>10.4f}")

overall_f1 = f1_score(overall_labels, overall_preds, average='macro', zero_division=0)
print("-" * 30)
print(f"{'TOTAL':>6}  {len(overall_preds):>7}  {overall_f1:>10.4f}")
