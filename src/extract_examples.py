"""
Extract concrete qualitative examples for Bengali and Albanian, formatted
for direct inclusion in the LaTeX paper. Shows the original BBC evidence
(cross-lingual noise) vs Wikipedia evidence (in-language), and whether the
model's prediction changed.

Run after you have saved:
  pred_baseline.json  -- predictions with original BBC evidence
  pred_wiki_bn.json   -- predictions with Bengali Wikipedia evidence
  pred_wiki_sq.json   -- predictions with Albanian Wikipedia evidence

Usage:
  python extract_examples.py
"""

import json
import random
from constants import XFACT_LABEL2IDX, XFACT_IDX2LABEL

random.seed(99)

label2idx = XFACT_LABEL2IDX
idx2label = XFACT_IDX2LABEL

BASE = '../CORA/mDPR'
DATA = '../data/x-fact'

# Load everything
rows = []
with open(f'{DATA}/zeroshot.tsv', 'r', encoding='utf-8') as f:
    header = None
    for i, line in enumerate(f):
        parts = line.rstrip('\n').split('\t')
        if i == 0:
            header = parts
            continue
        if len(parts) < len(header):
            continue
        rows.append(dict(zip(header, parts)))

with open(f'{BASE}/retrieved_docs/zeroshot.xict.json') as f:
    bbc = json.load(f)
with open(f'{BASE}/retrieved_docs_bengali/zeroshot.xict.json') as f:
    wiki_bn = json.load(f)
with open(f'{BASE}/retrieved_docs_albanian/zeroshot.xict.json') as f:
    wiki_sq = json.load(f)
with open('../outputs/test_pred_baseline_zeroshot.json') as f:
    pred_base = json.load(f)['output']
with open('../outputs/test_pred_bengali_zeroshot.json') as f:
    pred_bn = json.load(f)['output']
# Albanian predictions: use new file if available, else fall back to baseline
import os
with open('../outputs/pred_wiki_sq.json') as f:
    pred_sq = json.load(f)['output']


def top_text(ctxs, n=1):
    if not ctxs:
        return 'N/A', 'N/A'
    c = ctxs[0]
    title = c.get('title', '')[:60]
    text  = c.get('text', '').split('<sep>')[-1].strip()[:180]
    return title, text


def collect(lang, wiki_data, pred_wiki):
    candidates = []
    for i, row in enumerate(rows):
        if row.get('language') != lang:
            continue
        gold = label2idx.get(row['label'], -1)
        if gold == -1:
            continue
        bbc_title, bbc_text = top_text(bbc[i].get('ctxs', []))
        bbc_lang = bbc[i].get('ctxs', [{}])[0].get('id', '??')[:2]
        w_title, w_text = top_text(wiki_data[i].get('ctxs', []))
        w_lang = wiki_data[i].get('ctxs', [{}])[0].get('id', '??')[:2]
        pb = pred_base[i]
        pw = pred_wiki[i]
        candidates.append({
            'claim':      row.get('claim', '')[:120],
            'gold':       idx2label[gold],
            'bbc_lang':   bbc_lang,
            'bbc_title':  bbc_title,
            'bbc_text':   bbc_text,
            'wiki_lang':  w_lang,
            'wiki_title': w_title,
            'wiki_text':  w_text,
            'pred_base':  idx2label[pb],
            'pred_wiki':  idx2label[pw],
            'changed':    pb != pw,
            'base_correct': pb == gold,
            'wiki_correct': pw == gold,
        })
    return candidates


bn_examples = collect('bn', wiki_bn, pred_bn)
sq_examples = collect('sq', wiki_sq, pred_sq)

# prefer examples where prediction changed or wikipedia corrected an error
def priority(e):
    if e['changed'] and e['wiki_correct'] and not e['base_correct']:
        return 0   # wikipedia fixed a wrong prediction
    if e['changed']:
        return 1   # prediction changed (either direction)
    return 2       # no change

bn_examples.sort(key=priority)
sq_examples.sort(key=priority)

def print_examples(examples, lang_name, n=2):
    print(f'\n{"="*72}')
    print(f'  {lang_name} examples')
    print(f'{"="*72}')
    for ex in examples[:n]:
        changed_str = ''
        if ex['changed']:
            if ex['wiki_correct'] and not ex['base_correct']:
                changed_str = '  [Wikipedia FIXED this prediction]'
            else:
                changed_str = '  [prediction changed]'
        print(f'\nClaim:       {ex["claim"]}')
        print(f'Gold label:  {ex["gold"]}')
        print(f'\nBBC evidence (retrieved language: {ex["bbc_lang"]}):')
        print(f'  Title: {ex["bbc_title"]}')
        print(f'  Text:  {ex["bbc_text"]}')
        print(f'\nWikipedia evidence (retrieved language: {ex["wiki_lang"]}):')
        print(f'  Title: {ex["wiki_title"]}')
        print(f'  Text:  {ex["wiki_text"]}')
        print(f'\nBaseline prediction:   {ex["pred_base"]}')
        print(f'Wikipedia prediction:  {ex["pred_wiki"]}{changed_str}')
        print(f'{"-"*72}')

print_examples(bn_examples, 'Bengali (bn)', n=2)
print_examples(sq_examples, 'Albanian (sq)', n=2)

# Also print LaTeX-friendly version for copy-pasting
print('\n\n' + '='*72)
print('LaTeX table rows (copy into paper):')
print('='*72)
for lang_name, examples in [('Bengali', bn_examples[:2]), ('Albanian', sq_examples[:2])]:
    for ex in examples:
        changed_note = r'\checkmark' if ex['changed'] else '---'
        correct_note = 'W' if ex['wiki_correct'] else ('B' if ex['base_correct'] else 'neither')
        print(f'% [{lang_name}] gold={ex["gold"]} base={ex["pred_base"]} wiki={ex["pred_wiki"]}')
        print(f'% BBC lang={ex["bbc_lang"]}: {ex["bbc_title"][:50]}')
        print(f'% Wiki lang={ex["wiki_lang"]}: {ex["wiki_title"][:50]}')
        print()
