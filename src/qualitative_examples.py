"""
Print qualitative examples showing how evidence changes between the
original mDPR corpus and language-specific Wikipedia retrieval.

For each target language we find claims where:
  - The BBC evidence is clearly cross-lingual noise (different language)
  - The Wikipedia evidence is in the target language
  - Ideally the prediction changed between conditions

Output is formatted for easy copy-paste into a LaTeX table or appendix.

Usage:
  python qualitative_examples.py \
    --lang bn \
    --wiki_dir ../CORA/mDPR/retrieved_docs_bengali/ \
    --pred_baseline ../outputs/pred_baseline.json \
    --pred_wiki    ../outputs/pred_wiki_bn.json \
    --n_examples 3
"""

import json
import argparse
import random
from collections import defaultdict

from constants import XFACT_LABEL2IDX, XFACT_IDX2LABEL

parser = argparse.ArgumentParser()
parser.add_argument('--lang', required=True,
                    help='Target language code, e.g. bn or sq')
parser.add_argument('--bbc_dir',
                    default='../CORA/mDPR/retrieved_docs/')
parser.add_argument('--wiki_dir', required=True,
                    help='Directory with Wikipedia-based retrieval JSONs')
parser.add_argument('--pred_baseline',
                    default='../outputs/pred_baseline.json',
                    help='Predictions from baseline (BBC) evidence')
parser.add_argument('--pred_wiki',
                    default=None,
                    help='Predictions from Wikipedia evidence (optional)')
parser.add_argument('--test_path',
                    default='../data/x-fact/zeroshot.tsv')
parser.add_argument('--n_examples', default=3, type=int)
parser.add_argument('--seed', default=42, type=int)
parser.add_argument('--prefer_changed', action='store_true',
                    help='Prefer examples where prediction changed')
args = parser.parse_args()

random.seed(args.seed)

label2idx = XFACT_LABEL2IDX
idx2label = XFACT_IDX2LABEL

# Load claim rows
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

# Load retrieved docs for both conditions
split_name = args.test_path.split('/')[-1].replace('.tsv', '.xict.json')

with open(f"{args.bbc_dir.rstrip('/')}/{split_name}") as f:
    bbc_data = json.load(f)
with open(f"{args.wiki_dir.rstrip('/')}/{split_name}") as f:
    wiki_data = json.load(f)

# Load predictions if provided
baseline_preds = None
wiki_preds = None
if args.pred_baseline:
    try:
        with open(args.pred_baseline) as f:
            baseline_preds = json.load(f)['output']
    except FileNotFoundError:
        print(f"[warn] pred_baseline not found, skipping prediction comparison")

if args.pred_wiki:
    try:
        with open(args.pred_wiki) as f:
            wiki_preds = json.load(f)['output']
    except FileNotFoundError:
        print(f"[warn] pred_wiki not found, skipping prediction comparison")

# Collect candidates for the target language
candidates = []
for i, row in enumerate(rows):
    if row.get('language') != args.lang:
        continue
    if i >= len(bbc_data) or i >= len(wiki_data):
        continue

    gold_label = label2idx.get(row['label'], -1)
    if gold_label == -1:
        continue

    bbc_ctxs = bbc_data[i].get('ctxs', [])
    wiki_ctxs = wiki_data[i].get('ctxs', [])

    # detect the language of BBC evidence from passage ID prefix
    bbc_lang = bbc_ctxs[0].get('id', '??')[:2] if bbc_ctxs else '??'
    wiki_lang = wiki_ctxs[0].get('id', '??')[:2] if wiki_ctxs else '??'

    pred_base = baseline_preds[i] if baseline_preds else None
    pred_wiki = wiki_preds[i] if wiki_preds else None

    prediction_changed = (pred_base is not None and
                          pred_wiki is not None and
                          pred_base != pred_wiki)

    candidates.append({
        'idx': i,
        'claim': row.get('claim', ''),
        'gold_label': idx2label[gold_label],
        'bbc_top_title': bbc_ctxs[0].get('title', '') if bbc_ctxs else '',
        'bbc_top_text': bbc_ctxs[0].get('text', '').split('<sep>')[-1][:200] if bbc_ctxs else '',
        'bbc_lang': bbc_lang,
        'wiki_top_title': wiki_ctxs[0].get('title', '') if wiki_ctxs else '',
        'wiki_top_text': wiki_ctxs[0].get('text', '').split('<sep>')[-1][:200] if wiki_ctxs else '',
        'wiki_lang': wiki_lang,
        'pred_baseline': idx2label[pred_base] if pred_base is not None else 'N/A',
        'pred_wiki': idx2label[pred_wiki] if pred_wiki is not None else 'N/A',
        'prediction_changed': prediction_changed,
    })

# Prioritise examples where the prediction changed, if requested
if args.prefer_changed:
    changed = [c for c in candidates if c['prediction_changed']]
    unchanged = [c for c in candidates if not c['prediction_changed']]
    pool = changed + unchanged
else:
    pool = candidates

sample = random.sample(pool, min(args.n_examples, len(pool)))

# Print results
lang = args.lang
print(f"\n{'='*70}")
print(f"Qualitative examples for language: {lang}  ({len(candidates)} claims total)")
print(f"{'='*70}\n")

for ex in sample:
    print(f"Claim [{lang}]:  {ex['claim'][:120]}")
    print(f"Gold label:     {ex['gold_label']}")
    print()
    print(f"BBC evidence    (lang={ex['bbc_lang']}):")
    print(f"  Title: {ex['bbc_top_title'][:80]}")
    print(f"  Text:  {ex['bbc_top_text'][:160]}")
    print()
    print(f"Wikipedia evidence (lang={ex['wiki_lang']}):")
    print(f"  Title: {ex['wiki_top_title'][:80]}")
    print(f"  Text:  {ex['wiki_top_text'][:160]}")
    print()
    if ex['pred_baseline'] != 'N/A':
        changed_str = ' <-- CHANGED' if ex['prediction_changed'] else ''
        print(f"Baseline pred:  {ex['pred_baseline']}")
        print(f"Wikipedia pred: {ex['pred_wiki']}{changed_str}")
    print(f"{'-'*70}\n")
