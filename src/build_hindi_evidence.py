import json
import os
import re
import argparse

from datasets import load_dataset
from rank_bm25 import BM25Okapi
from tqdm import tqdm

PASSAGE_WORD_LIMIT = 100
TOP_K = 5
MAX_ARTICLES = 50_000
TARGET_LANG = 'hi'
WIKI_CONFIG = '20231101.hi'


def chunk_article(title, text):
    text = re.sub(r'\s+', ' ', text).strip()
    words = text.split()
    passages = []
    for start in range(0, len(words), PASSAGE_WORD_LIMIT):
        chunk = ' '.join(words[start:start + PASSAGE_WORD_LIMIT])
        if len(chunk.split()) < 10:
            continue
        # CONCRETE data.py expects "title<sep>passage_text" format
        passages.append({'title': title, 'text': f"{title}<sep>{chunk}"})
    return passages


def tokenize(text):
    return text.lower().split()


def load_lang_col(tsv_path):
    # read only first column to avoid issues with tabs inside claim text
    langs = []
    with open(tsv_path, 'r', encoding='utf-8') as f:
        for i, line in enumerate(f):
            if i == 0:
                continue
            parts = line.strip().split('\t')
            if parts:
                langs.append(parts[0])
    return langs


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--retrieval_dir', default='../CORA/mDPR/retrieved_docs/')
    parser.add_argument('--data_dir', default='../data/x-fact/')
    parser.add_argument('--output_dir', default='../CORA/mDPR/retrieved_docs_hindi/')
    parser.add_argument('--max_articles', default=MAX_ARTICLES, type=int)
    parser.add_argument('--top_k', default=TOP_K, type=int)
    args = parser.parse_args()

    os.makedirs(args.output_dir, exist_ok=True)

    print(f"Loading Hindi Wikipedia ({WIKI_CONFIG})...")
    wiki = load_dataset("wikimedia/wikipedia", WIKI_CONFIG, split="train")
    print(f"Total articles: {len(wiki)}")

    print(f"Chunking up to {args.max_articles} articles...")
    passages = []
    for i, article in enumerate(tqdm(wiki)):
        if i >= args.max_articles:
            break
        if not article['text'].strip():
            continue
        passages.extend(chunk_article(article['title'], article['text']))
    print(f"Total passages: {len(passages)}")

    for idx, p in enumerate(passages):
        p['id'] = f"hi_{idx}"

    print("Building BM25 index...")
    corpus_tokens = [tokenize(p['text']) for p in tqdm(passages)]
    bm25 = BM25Okapi(corpus_tokens)

    splits = ['zeroshot', 'test.all', 'dev.all', 'train.all']
    for split in splits:
        src_path = os.path.join(args.retrieval_dir, f"{split}.xict.json")
        if not os.path.exists(src_path):
            print(f"Skipping {split} (not found)")
            continue

        tsv_name = 'zeroshot.tsv' if split == 'zeroshot' else f"{split}.tsv"
        lang_col = load_lang_col(os.path.join(args.data_dir, tsv_name))

        with open(src_path, 'r') as f:
            data = json.load(f)

        replaced = 0
        for i, entry in enumerate(tqdm(data, desc=split)):
            if i >= len(lang_col) or lang_col[i] != TARGET_LANG:
                continue
            query_tokens = tokenize(entry['question'])
            scores = bm25.get_scores(query_tokens)
            top_idx = sorted(range(len(scores)), key=lambda x: scores[x], reverse=True)[:args.top_k]
            entry['ctxs'] = [
                {'id': passages[j]['id'], 'title': passages[j]['title'],
                 'text': passages[j]['text'], 'score': float(scores[j])}
                for j in top_idx
            ]
            replaced += 1

        print(f"  Replaced {replaced} Hindi claims")
        dst_path = os.path.join(args.output_dir, f"{split}.xict.json")
        with open(dst_path, 'w') as f:
            json.dump(data, f)
        print(f"  Saved to {dst_path}")


if __name__ == '__main__':
    main()
