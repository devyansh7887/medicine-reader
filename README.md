# Handwritten medicine reader

**Publication status** • This checkout contains the prediction CSV, aggregate results, training and decision code, and experiment documentation. The HOG module, model checkpoints, lexicon and per-image validation artifacts are absent. The reproduction commands below describe the complete local build. This checkout alone cannot run inference yet.

The packaged predictor runs locally. The accompanying **REPORT.md** gives validation results, **RL.md** describes the reward and fine-tuning experiment, and **TASK3.md** proposes a separate evaluation. This is an assessment prototype. A model output is not a verified prescription.

## Run

Clone the repository or extract the entire archive. Keep all files under weights together. The predictor rebuilds the two checkpoints in a temporary folder and checks their SHA-256 hashes automatically. Allow 250 MiB of temporary disk space. After a full refit, the local unsharded checkpoints take precedence. From the directory containing predict.py, use Python 3.12.

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python predict.py --images Dataset/Test_Set_500 --lexicon lexicon.txt --out preds.csv
python -m unittest -v
```

The general interface is `python predict.py --images <DIR> --lexicon <FILE> --out preds.csv`. Inference uses the included weights and needs no internet, credentials or training data. The CPU install was tested on Linux x86-64. A compatible CUDA PyTorch installation can also be used. Remove the two torch pins before installing on a notebook with preinstalled GPU PyTorch.

- Supply a flat directory of JPG, PNG, BMP, TIFF or WebP crops. One row per image is written in sorted order with the header `filename,prediction`. Unreadable inputs fail visibly.
- The lexicon accepts UTF-8 names separated by newlines or a CSV/TSV with a name, medicine_name, drug_name, Text or label column. The included file uses the most frequent training spelling for each normalized label. Pass the assessor's lexicon if available. The reader returns its matching spelling.
- `[REVIEW]` means explicit abstention, including when the best candidate is missing from the supplied lexicon. It never stands for a medicine. Any evaluator requiring a name on every row will count these as misses. The assessment gave no abstention syntax or official scoring function. The report includes forced-choice results.
- `check_submission.py` verifies the bundled CSV against the original image directory without opening test labels. No test labels, training crops or test crops are included.

## Reproduce the experiment

Place the unzipped Dataset folder next to predict.py. Only Train_Label.csv and Train_Set are required for fitting. The full reproduction requires internet to obtain the public Microsoft checkpoint, or set TROCR_PATH to a local copy of the pinned revision. The included encoder is sufficient for inference.

```bash
python -m pip install -r requirements-train.txt
export OPENBLAS_NUM_THREADS=3
python hog.py
python split.py
python raw_ocr.py
python vision.py
python export_encoder.py
python evaluate.py
python diagnostics.py
python select_model.py
python predict.py --images Dataset/Test_Set_500 --lexicon lexicon.txt --out preds.csv
python check_submission.py
```

Training generates intermediate feature matrices locally. Reuse the included split.csv for exactly the reported groups. The original experiment used CPU PyTorch 2.16.0, Transformers 4.49.0, NumPy 2.3.5, Pillow 13.0.0 and OpenCV 4.13.0.92. The inference requirements use a separate clean environment. Numerical differences across PyTorch and BLAS builds may shift close ties. Use the saved predictions and metrics to inspect the original runs.

## Evidence

| File | Contents |
| --- | --- |
| split.csv | Training filenames, decoded grayscale hashes, visual group and fold |
| metrics.csv | Literal and normalized matches, wrong names, referrals, coverage, utility |
| validation.csv | Per-crop reference, training support, model outputs, candidate ranks and supervised probabilities |
| ocr.csv | Greedy validation transcriptions before cleanup |
| slices.csv | Unseen, rare and frequent label results |
| signal.json | Reward variation, candidate ceilings and paired bootstrap intervals |
| coverage.csv | Risk at fixed acceptance counts for the top ridge candidate |
| costs.csv | Sensitivity to wrong-name penalties |
| selection.txt | Configuration chosen before final refitting |
| preds.csv | Predictions for all supplied test images |

## Sources and provenance

- Assessment archive supplied by the reviewer. Use the original archive for reproduction. This copy had no separate valid-name list.
- [Microsoft TrOCR small handwritten](https://huggingface.co/microsoft/trocr-small-handwritten/tree/b4648cfa171985a6745f37ddd637e98c0da958ac). The encoder used in the experiment is a safetensors export of the checkpoint's DeiT backbone without its unused pooler. Upstream pytorch_model.bin SHA-256 is `1b83102cbc1520dee1c3937ac334da83da18cf4683d46ebd1bd4e93ebe584dd7`. Original model rights remain with the upstream authors.
- [Li et al., TrOCR, 2021](https://arxiv.org/abs/2109.10282). The experiment compares the original greedy decoder with recognition from frozen visual features.

## Code map

| Implementation | File and starting line |
| --- | --- |
| Lexicon parser, image encoder, batched inference, command line | predict.py 21, 56, 80, 89 |
| Visual grouping | split.py 33 |
| Frozen transformer features | vision.py 33 |
| Kernel fit, retrieval, final cutoff | model.py 35, 48, 94 |
| Outcome scoring, bandit, terminal step | reward.py 31, 51, 81 |
| Out-of-fold statistics, action rewards, policy training | bandit.py 9, 26, 42 |
| Bootstrap, validation comparison | evaluate.py 30, 38 |
