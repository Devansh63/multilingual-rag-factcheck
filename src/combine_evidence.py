"""
Merge original BBC evidence with language-specific Wikipedia evidence.

For each claim in the target language, we take passages from both
sources and keep the top-5 by BM25 score. This tests whether Wikipedia
is complementary to BBC or redundant once BBC coverage exists.

Usage:
  python combine_evidence.py --lang bn \
    --bbc_dir ../CORA/mDPR/retrieved_docs/ \
    --wiki_dir ../CORA/mDPR/retrieved_docs_bengali/ \
    --output_dir ../CORA/mDPR/retrieved_docs_bengali_combined/ \
    --data_dir ../data/x-fact/
"""

import json
import os
import argparse

from tqdm import tqdm

TOP_K = 5


def load_lang_col(tsv_path: str) -> list[str]:
    langs = []
    with open(tsv_path, 'r', encoding='utf-8') as f:
        for i, line in enumerate(f):
            if i == 0:
                continue
            parts = line.strip().split('\t')
            if parts:
                langs.append(parts[0])
    return langs


def merge_ctxs(bbc_ctxs: list, wiki_ctxs: list, top_k: int) -> list:
    # pool all passages from both sources, then keep top-k by score
    combined = bbc_ctxs + wiki_ctxs
    combined.sort(key=lambda c: c.get('score', 0.0), reverse=True)
    return combined[:top_k]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--lang', required=True,
                        help='Target language code, e.g. bn or sq')
    parser.add_argument('--bbc_dir', default='../CORA/mDPR/retrieved_docs/')
    parser.add_argument('--wiki_dir', required=True,
                        help='Directory with Wikipedia-based evidence JSONs')
    parser.add_argument('--output_dir', required=True)
    parser.add_argument('--data_dir', default='../data/x-fact/')
    parser.add_argument('--top_k', default=TOP_K, type=int)
    args = parser.parse_args()

    os.makedirs(args.output_dir, exist_ok=True)

    splits = ['zeroshot', 'test.all', 'dev.all', 'train.all']
    for split in splits:
        bbc_path = os.path.join(args.bbc_dir, f"{split}.xict.json")
        wiki_path = os.path.join(args.wiki_dir, f"{split}.xict.json")
        if not os.path.exists(bbc_path) or not os.path.exists(wiki_path):
            print(f"Skipping {split} (missing file)")
            continue

        tsv_name = 'zeroshot.tsv' if split == 'zeroshot' else f"{split}.tsv"
        lang_col = load_lang_col(os.path.join(args.data_dir, tsv_name))

        with open(bbc_path, 'r') as f:
            bbc_data = json.load(f)
        with open(wiki_path, 'r') as f:
            wiki_data = json.load(f)

        assert len(bbc_data) == len(wiki_data), \
            f"Length mismatch in {split}: {len(bbc_data)} vs {len(wiki_data)}"

        merged = 0
        for i, (bbc_entry, wiki_entry) in enumerate(tqdm(
                zip(bbc_data, wiki_data), total=len(bbc_data), desc=split)):
            if i >= len(lang_col) or lang_col[i] != args.lang:
                continue
            bbc_entry['ctxs'] = merge_ctxs(
                bbc_entry.get('ctxs', []),
                wiki_entry.get('ctxs', []),
                args.top_k,
            )
            merged += 1

        print(f"  Merged evidence for {merged} {args.lang} claims")
        dst_path = os.path.join(args.output_dir, f"{split}.xict.json")
        with open(dst_path, 'w') as f:
            json.dump(bbc_data, f)
        print(f"  Saved to {dst_path}")


if __name__ == '__main__':
    main()
