# Learning when to name a medicine

## What ran

The reader sees one crop at a time. A fixed image model retrieves three candidate names. A small shared neural network scores each candidate using its ridge score, the top three scores, the gap to the strongest competitor, nearest visual similarities, agreement with the nearest crop, log support and rank indicators. Its fourth action sends the crop for review. The review logit is fixed at zero, so the other logits represent preference relative to review. No filename, reference, group, split or reward enters the network.

There is no second observation after a decision. This makes a one-step contextual bandit appropriate. Because a label lets us compute the reward of every action, I use **full-information expected reward optimization**. It gives the exact policy gradient over four possible actions. Sampling actions for training would add noise. This experiment fine-tunes the decision head only. It does not fine-tune TrOCR's vision transformer or text decoder.

## Objective and safeguards

| Response | Reward | Reason |
| --- | ---: | --- |
| Correct | +1 | Exact after case folding and whitespace normalization |
| Explicit review | −0.25 | Uses limited human attention |
| Unrecognized transcription | −1 | Detectable failure in a free-text baseline |
| Wrong registered name | −4 | Plausible substitution |
| Malformed or unlisted bandit action | −5 | No credit for escaping the action space |

These costs express a preference for avoiding substitutions. They are assumptions, not measured patient harm. The training-name list includes words such as Tablet and Diet. Treating every registered label as a medicine is a conservative proxy. Missing real names can still slip through an open-text check. A reviewed formulary with strength and alias identifiers is needed for clinical evaluation.

The categorical head can only return a listed candidate or the review token. A dose change is a different answer. No edit-distance bonus, substring matching, or credit for naming multiple possibilities is allowed. The evaluator gives each action a single terminal score. The open OCR baseline has a separate invalid-string category. Free-text rewards alone would be exploitable by appending junk to a wrong name, so the trainable head cannot emit arbitrary strings.

For a candidate with calibrated probability p, expected reward is 5p − 4. Choosing it beats review when p > 0.75. A supervised softmax with that cutoff is therefore a serious baseline. This derivation also explains why optimizing ordinary accuracy alone pushes toward guessing.

## Training procedure

1. Freeze the outer validation groups. Split the remaining visual groups into four folds. For every fold, center features and fit a classifier on the other three. Record the held-out candidates and statistics. A name absent from that fold's vocabulary has no correct candidate. Do not insert the reference.
2. Standardize the stacked out-of-fold statistics. Train an 11 → 16 → 1 shared tanh scorer with AdamW for 160 full-batch updates at learning rate 0.025. The supervised target is the correct index if present, otherwise review. Freeze a copy of its distribution as the reference.
3. Enumerate all four actions with independent one-step environment resets. Maximize the mean of Σₐ π(a|x)[r(a) − 0.3 log(π(a|x)/π₀(a|x))] for 100 AdamW updates at 0.009. Use seed 42. KL regularization discourages abrupt departures from the supervised policy. Evaluate deterministic argmax separately from stochastic samples.
4. Compare against always-review, always-common, forced classification, supervised argmax and the analytic cutoff. Inspect whether gains survive the paired bootstrap and how much review they require. Lock the view and policy, then refit on all training groups. No model selection uses the test set.

## Attempts to break the reward

Run `python -m unittest -v`. The suite probes missing strengths, zero-width suffixes, Cyrillic look-alikes, blank responses, lists, injected newlines, appended punctuation or digits, very long outputs, multiple answers, invalid action types and retrying after seeing a reward. All unlisted actions receive −5. Case and ordinary spacing variants are normalized at evaluation. Punctuation and strengths are preserved. A deliberately wrong dose that is a valid candidate receives −4.

Always-review guarantees −0.25, so compare against it explicitly. An always-common policy exposes class imbalance. The candidate-recall ceiling and the number of rollouts with both success and failure distinguish genuine ranking opportunities from variation due solely to penalties. A positive learning signal does not guarantee that RL beats a calibrated threshold.

## Next experiment on free compute

- Fit the same four-fold pipeline on a free GPU, caching the three patch summaries once. Within each fitting fold, reserve whole groups for calibration and early stopping. Compare temperature scaling and a reward-weighted supervised baseline. Use the same image augmentations, candidate count and compute budget for each comparison.
- If the oracle gap is mostly missing names, improve candidate recall first. Fine-tune the final two encoder blocks using rank-8 adapters on query and value projections with supervised contrastive loss for repeated labels. Include visually close wrong names and dose variants as hard negatives. Keep singletons for supervised text decoding. Rebuild the retrieval bank and regenerate out-of-fold candidates after any encoder change.
- For end-to-end policy updates, freeze candidate IDs for one epoch, feed differentiable image-to-prototype similarities to the scorer, and update adapters with the same enumerated objective. Start with mixed precision, batches of 8, four-step accumulation, gradient clipping at 1, adapter learning rate 0.00001 and head learning rate 0.0001. Refresh candidates each epoch. Limit to three epochs, log KL, entropy, rare-name results, coverage and wrong-name rates. Use three seeds if compute permits.
- Keep a locked writer-disjoint audit set when writer IDs become available. Compare at equal coverage and sweep substitution costs 2, 4 and 8. Reject a change if its advantage depends on excessive referral, if it increases wrong-name risk at matched coverage, or if it fails on unseen writers. Keep a human review path. No prediction should trigger automatic dispensing.
