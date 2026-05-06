import json
import os
import argparse
import random
import numpy as np
import torch
from transformers import AutoTokenizer
from tqdm import tqdm

from model import BERTModelForClassification
from constants import XFACT_LABEL2IDX, XFACT_IDX2LABEL, LANG_CODE2COUNTRY
from xfact_eval import calculate_fscore
from utils import read_data

seed = 42
random.seed(seed)
np.random.seed(seed)
torch.manual_seed(seed)

device = torch.device("mps") if torch.backends.mps.is_available() else torch.device("cpu")
print(f"Using device: {device}")

parser = argparse.ArgumentParser()
parser.add_argument('--checkpoint_path', required=True)
parser.add_argument('--test_path', required=True)
parser.add_argument('--retrieval_dir', default='../CORA/mDPR/retrieved_docs/')
parser.add_argument('--model_name', default='bert-base-multilingual-cased')
parser.add_argument('--max_sequence_length', default=512, type=int)
parser.add_argument('--eval_batch_size', default=8, type=int)
parser.add_argument('--max_examples', default=500, type=int,
                    help='Cap examples for fast sweep; use -1 for full set')
# keep n_candidates=5 to match checkpoint architecture
parser.add_argument('--n_candidates', default=5, type=int)
parser.add_argument('--n_classes', default=7, type=int)
parser.add_argument('--disable_retrieval', action='store_true', default=False)
parser.add_argument('--use_mbert_retrieval', action='store_true')
parser.add_argument('--use_mdpr_retrieval', action='store_true')
parser.add_argument('--use_bm25_retrieval', action='store_true')
parser.add_argument('--use_google_search', action='store_true')
parser.add_argument('--do_monolingual_retrieval', action='store_true')
parser.add_argument('--do_monolingual_eval', action='store_true')
parser.add_argument('--remove_lang', default=None)
parser.add_argument('--training_subset_langs', nargs='+', default=[])
args = parser.parse_args()

test_name = args.test_path.split('/')[-1].replace('.tsv', '.xict.json')
retrieval_path = os.path.join(args.retrieval_dir, test_name)
test_examples = read_data(args.test_path, args)

print("Loading model...")
# copy args so we can force n_candidates=5 without modifying the original namespace
args_copy = argparse.Namespace(**vars(args))
args_copy.n_candidates = 5
model = BERTModelForClassification(args.model_name, args_copy).to(device)
checkpoint = torch.load(args.checkpoint_path, map_location=device, weights_only=False)
# older checkpoints saved position_ids as a buffer; newer transformers don't expect it
checkpoint['model'].pop('bert.embeddings.position_ids', None)
model.load_state_dict(checkpoint['model'], strict=True)
model.eval()
print("Model loaded.")

tokenizer = AutoTokenizer.from_pretrained(args.model_name)

with open(retrieval_path, 'r') as f:
    all_retrieved = json.load(f)

label2idx = XFACT_LABEL2IDX


def make_batch_for_k(entries, tsv_rows, max_k: int, max_len: int):
    """Build tokenized tensors, using only the top max_k retrieved passages.
    Unused slots are padded with empty strings so the batch shape stays fixed at 5."""
    input_ids_list, attn_list, cand_ids_list, cand_attn_list, label_list = [], [], [], [], []

    for row, entry in zip(tsv_rows, entries):
        label = label2idx[row.label]
        ctxs = entry['ctxs'][:max_k]
        top_k_texts = [p['text'].split('<sep>')[1] for p in ctxs]
        top_k_texts += [''] * (5 - len(top_k_texts))  # pad to 5 slots

        claim_str = (
            f"Claim made by {row.claimant} on {row.claimDate.split('T')[0]}, "
            f"reported in {LANG_CODE2COUNTRY[row.language]}: {row.claim}"
        )
        inp = tokenizer(claim_str, max_length=max_len, padding='max_length', truncation=True)
        cands = tokenizer(top_k_texts, max_length=max_len, padding='max_length', truncation=True)

        input_ids_list.append(inp['input_ids'])
        attn_list.append(inp['attention_mask'])
        cand_ids_list.append(cands['input_ids'])
        cand_attn_list.append(cands['attention_mask'])
        label_list.append(label)

    return (
        torch.tensor(input_ids_list, dtype=torch.long).to(device),
        torch.tensor(attn_list, dtype=torch.long).to(device),
        torch.tensor(cand_ids_list, dtype=torch.long).to(device),
        torch.tensor(cand_attn_list, dtype=torch.long).to(device),
        torch.tensor(label_list, dtype=torch.long).to(device),
    )


rows = list(test_examples.itertuples())
if args.max_examples > 0:
    rows = rows[:args.max_examples]
    all_retrieved = all_retrieved[:args.max_examples]
    print(f"Using first {len(rows)} examples for fast sweep")
batch_size = args.eval_batch_size

print("\nRunning top-k sweep...\n")
results = {}
for k in [0, 1, 2, 3, 5]:
    all_preds, all_labels = [], []
    with torch.no_grad():
        for start in tqdm(range(0, len(rows), batch_size), desc=f"k={k}"):
            batch_rows = rows[start:start + batch_size]
            batch_entries = all_retrieved[start:start + batch_size]
            ids, attn, cids, cattn, labels = make_batch_for_k(
                batch_entries, batch_rows, k, args.max_sequence_length
            )
            logits = model(ids, attention_mask=attn,
                           candidate_input_ids=cids,
                           candidate_attention_mask=cattn)
            preds = logits.argmax(dim=1)
            all_preds.append(preds)
            all_labels.append(labels)

    all_preds = torch.cat(all_preds).cpu().numpy()
    all_labels = torch.cat(all_labels).cpu().numpy()
    f1 = calculate_fscore(all_preds, all_labels, test_examples.head(len(all_preds)).itertuples())
    results[k] = f1
    print(f"k={k}: Macro-F1 = {f1:.4f}")

print("\nSummary:")
print(f"{'k':>4}  {'Macro-F1':>10}")
for k, f1 in results.items():
    print(f"{k:>4}  {f1:>10.4f}")
