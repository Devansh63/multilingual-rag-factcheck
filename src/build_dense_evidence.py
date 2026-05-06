import json
import os
import re
import argparse
import numpy as np
from tqdm import tqdm

from datasets import load_dataset
from sentence_transformers import SentenceTransformer
import torch


PASSAGE_WORD_LIMIT = 100
TOP_K = 5
MAX_ARTICLES = 50_000
TARGET_LANG = 'no'
WIKI_CONFIG = '20231101.no'
MODEL_NAME = 'paraphrase-multilingual-mpnet-base-v2'


def chunk_article(title: str, text: str) -> list[dict]:
    text = re.sub(r'\s+', ' ', text).strip()
    words = text.split()
    passages = []
    for start in range(0, len(words), PASSAGE_WORD_LIMIT):
        chunk = ' '.join(words[start:start + PASSAGE_WORD_LIMIT])
        if len(chunk.split()) < 10:
            continue
        passages.append({
            'title': title,
            # CONCRETE data.py expects "title<sep>passage_text" format
            'text': f"{title}<sep>{chunk}",
            'raw': chunk,
        })
    return passages


def cosine_similarity_batch(query_vec: np.ndarray, corpus_vecs: np.ndarray) -> np.ndarray:
    # pre-normalized embeddings from sentence-transformers, but normalize again to be safe
    q = query_vec / (np.linalg.norm(query_vec) + 1e-10)
    norms = np.linalg.norm(corpus_vecs, axis=1, keepdims=True) + 1e-10
    return (corpus_vecs / norms) @ q


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--retrieval_dir', default='../CORA/mDPR/retrieved_docs/')
    parser.add_argument('--data_dir', default='../data/x-fact/')
    parser.add_argument('--output_dir', default='../CORA/mDPR/retrieved_docs_norwegian_dense/')
    parser.add_argument('--max_articles', default=MAX_ARTICLES, type=int)
    parser.add_argument('--top_k', default=TOP_K, type=int)
    parser.add_argument('--batch_size', default=64, type=int)
    args = parser.parse_args()

    os.makedirs(args.output_dir, exist_ok=True)

    print(f"Loading Norwegian Wikipedia ({WIKI_CONFIG})...")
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
        p['id'] = f"no_dense_{idx}"

    device = 'mps' if torch.backends.mps.is_available() else 'cpu'
    print(f"Loading sentence encoder '{MODEL_NAME}' on {device}...")
    encoder = SentenceTransformer(MODEL_NAME, device=device)

    print("Encoding passages...")
    passage_embeddings = encoder.encode(
        [p['raw'] for p in passages],
        batch_size=args.batch_size,
        show_progress_bar=True,
        normalize_embeddings=True,
        convert_to_numpy=True,
    )
    print(f"Passage embeddings shape: {passage_embeddings.shape}")

    splits = ['zeroshot', 'test.all', 'dev.all', 'train.all']

    for split in splits:
        src_path = os.path.join(args.retrieval_dir, f"{split}.xict.json")
        if not os.path.exists(src_path):
            print(f"Skipping {split} (file not found)")
            continue

        print(f"\nProcessing {split}...")
        with open(src_path, 'r') as f:
            data = json.load(f)

        tsv_name = 'zeroshot.tsv' if split == 'zeroshot' else f"{split}.tsv"
        lang_col = []
        with open(os.path.join(args.data_dir, tsv_name), 'r', encoding='utf-8') as f:
            for i, line in enumerate(f):
                if i == 0:
                    continue
                parts = line.strip().split('\t')
                if parts:
                    lang_col.append(parts[0])

        no_indices = [i for i, lang in enumerate(lang_col) if lang == TARGET_LANG and i < len(data)]
        if not no_indices:
            print(f"  No {TARGET_LANG} claims found, copying unchanged")
            import shutil
            shutil.copy(src_path, os.path.join(args.output_dir, f"{split}.xict.json"))
            continue

        no_queries = [data[i]['question'] for i in no_indices]
        print(f"  Encoding {len(no_queries)} Norwegian queries...")
        query_embeddings = encoder.encode(
            no_queries,
            batch_size=args.batch_size,
            show_progress_bar=True,
            normalize_embeddings=True,
            convert_to_numpy=True,
        )

        replaced = 0
        for qi, claim_idx in enumerate(tqdm(no_indices, desc="Retrieving")):
            scores = cosine_similarity_batch(query_embeddings[qi], passage_embeddings)
            top_indices = np.argpartition(scores, -args.top_k)[-args.top_k:]
            top_indices = top_indices[np.argsort(scores[top_indices])[::-1]]

            data[claim_idx]['ctxs'] = [
                {'id': passages[j]['id'], 'title': passages[j]['title'],
                 'text': passages[j]['text'], 'score': float(scores[j])}
                for j in top_indices
            ]
            replaced += 1

        print(f"  Replaced evidence for {replaced} Norwegian claims")
        dst_path = os.path.join(args.output_dir, f"{split}.xict.json")
        with open(dst_path, 'w') as f:
            json.dump(data, f)
        print(f"  Saved to {dst_path}")


if __name__ == '__main__':
    main()
