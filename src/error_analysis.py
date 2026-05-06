import json
import argparse
import random
from collections import Counter

from constants import XFACT_LABEL2IDX, XFACT_IDX2LABEL

parser = argparse.ArgumentParser()
parser.add_argument('--test_path', required=True)
parser.add_argument('--pred_path', default='../outputs/test_pred.json')
parser.add_argument('--retrieval_dir', default='../CORA/mDPR/retrieved_docs/')
parser.add_argument('--n_samples', default=20, type=int)
parser.add_argument('--seed', default=42, type=int)
args = parser.parse_args()

random.seed(args.seed)

label2idx = XFACT_LABEL2IDX
idx2label = XFACT_IDX2LABEL

with open(args.pred_path, 'r') as f:
    pred_data = json.load(f)
preds = pred_data['output']

# Read line-by-line to handle embedded tabs in claim/evidence fields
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

split_name = args.test_path.split('/')[-1].replace('.tsv', '.xict.json')
retrieval_path = f"{args.retrieval_dir.rstrip('/')}/{split_name}"
with open(retrieval_path, 'r') as f:
    retrieved = json.load(f)

assert len(preds) == len(rows) == len(retrieved), \
    f"Length mismatch: {len(preds)} preds, {len(rows)} rows, {len(retrieved)} retrieved"

errors = []
for i, (pred, row, ctx) in enumerate(zip(preds, rows, retrieved)):
    gold_label = label2idx.get(row['label'], -1)
    if gold_label == -1:
        continue
    if pred != gold_label:
        errors.append({
            'idx': i,
            'language': row['language'],
            'claim': row['claim'],
            'gold': idx2label[gold_label],
            'pred': idx2label[pred],
            'ctxs': ctx.get('ctxs', [])[:5],
        })

print(f"Total errors: {len(errors)} / {len(preds)} ({len(errors)/len(preds)*100:.1f}%)\n")


def classify_error(error):
    ctxs = error['ctxs']
    claim_lang = error['language']
    if not ctxs or all(c.get('text', '').strip() == '' for c in ctxs):
        return 'no_evidence'
    # use the first two chars of the passage id as a language indicator
    ctx_langs = [c.get('id', '')[:2] for c in ctxs]
    dominant = Counter(ctx_langs).most_common(1)[0][0]
    if dominant == claim_lang:
        return 'same_lang_wrong'
    return 'cross_lang_wrong'


categories = Counter(classify_error(e) for e in errors)
print("Error categories:")
for cat, count in categories.items():
    print(f"  {cat}: {count} ({count/len(errors)*100:.1f}%)")

sample = random.sample(errors, min(args.n_samples, len(errors)))
print(f"\n--- {len(sample)} sampled errors ---\n")
for e in sample:
    print(f"[{e['language']}] Claim: {e['claim'][:120]}")
    print(f"  Gold: {e['gold']}  |  Predicted: {e['pred']}")
    print(f"  Category: {classify_error(e)}")
    if e['ctxs']:
        top = e['ctxs'][0]
        print(f"  Top evidence [{top.get('id','?')[:2]}]: {top.get('text', '')[:120]}")
    print()
