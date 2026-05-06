# multilingual-rag-factcheck

Reproduction and extension of [CONCRETE (Huang et al., COLING 2022)](https://arxiv.org/abs/2209.02071), a retrieval-augmented multilingual fact-checking system.

CONCRETE retrieves evidence via multilingual Dense Passage Retrieval (mDPR) and classifies claim veracity with a fine-tuned mBERT encoder. This repo reproduces the original results and adds five experiments:

- **Top-k sweep** - how does performance change as you vary retrieved passages from 0 to 5?
- **Albanian Wikipedia BM25** - replace junk BBC evidence for Albanian claims with in-language Wikipedia
- **Bengali Wikipedia BM25** - same for Bengali, which actually works (+2.4 F1)
- **Norwegian Wikipedia dense retrieval** - semantic retrieval with paraphrase-multilingual-mpnet-base-v2
- **Per-label error analysis** - finds that the model never predicts "complicated" (0 out of 264 gold instances)

Evaluated on the zero-shot split of [X-Fact](https://github.com/utahnlp/x-fact) (3,381 claims, 12 languages unseen during training).

## Results

| Condition | Overall Macro-F1 | Delta |
|---|---|---|
| Original paper (reported) | ~0.20 | - |
| Baseline reproduction | 0.1983 | - |
| + Bengali Wikipedia BM25 | 0.2037 | +0.0054 |
| + Albanian Wikipedia BM25 | 0.1972 | -0.0011 |
| + Norwegian dense retrieval | 0.1939 | -0.0044 |

Main finding: retrieval corpus coverage is the bottleneck for zero-shot languages, not model capacity. But just adding in-language Wikipedia doesn't always help - it depends on whether Wikipedia actually has relevant content for the claim domain.

## Setup

```bash
git clone https://github.com/Devansh63/multilingual-rag-factcheck
cd multilingual-rag-factcheck
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

You also need:
- The X-Fact dataset: download from https://github.com/utahnlp/x-fact and put it in `data/x-fact/`
- The CONCRETE checkpoint and mDPR retrieved docs from the original repo: https://github.com/KHuang21/CONCRETE

Put the checkpoint at `outputs/best.pt` and the retrieved docs at `CORA/mDPR/retrieved_docs/`.

## Running experiments

Run everything in order:
```bash
bash run_all_experiments.sh
```

Or run individual scripts from `src/`:

```bash
# baseline eval
python src/test.py --checkpoint_path outputs/best.pt \
  --test_path data/x-fact/zeroshot.tsv \
  --retrieval_dir CORA/mDPR/retrieved_docs/

# build Bengali Wikipedia evidence
python src/build_bengali_evidence.py \
  --output_dir CORA/mDPR/retrieved_docs_bengali/

# per-label analysis
python src/perlabel_analysis.py \
  --test_path data/x-fact/zeroshot.tsv \
  --pred_path outputs/test_pred_baseline_zeroshot.json
```

## Porting notes (Apple Silicon / no CUDA)

The original code targets CUDA. Changes made to run on MPS:
- `.cuda()` calls replaced with `.to(device)`
- `transformers.AdamW` updated to `torch.optim.AdamW`
- Stale `bert.embeddings.position_ids` key removed from checkpoint
- TSV reader rewritten line-by-line (pandas choked on embedded tabs in claim text)

## Repo structure

```
src/
  model.py                   - CONCRETE model (mBERT + cross-attention classifier)
  train.py                   - training loop
  test.py                    - evaluation
  data.py                    - data loading
  constants.py               - label maps
  build_bengali_evidence.py  - Bengali Wikipedia BM25 retrieval
  build_albanian_evidence.py - Albanian Wikipedia BM25 retrieval
  build_norwegian_evidence.py - Norwegian Wikipedia BM25 retrieval
  build_dense_evidence.py    - Norwegian Wikipedia dense retrieval
  combine_evidence.py        - merge BBC + Wikipedia evidence by score
  topk_analysis.py           - sweep k in {0,1,2,3,5}
  perlang_analysis.py        - per-language F1 breakdown
  perlabel_analysis.py       - per-label precision/recall/F1
  error_analysis.py          - confusion matrix and error patterns
  qualitative_examples.py    - print qualitative examples for a language
  extract_examples.py        - extract Bengali/Albanian examples for the paper
```

## Citation

```
@inproceedings{huang2022concrete,
  title={CONCRETE: Improving Cross-lingual Fact Checking with Cross-lingual Retrieval},
  author={Huang, Kung-Hsiang and Zhai, ChengXiang and Ji, Heng},
  booktitle={Proceedings of COLING 2022},
  year={2022}
}
```
