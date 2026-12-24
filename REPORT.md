# Reading handwritten medicine names

**I chose the combined TrOCR and gradient-feature model with a 0.75 confidence cutoff.** On 889 held-out crops it returned 467 names, of which 425 matched the reference. It made 42 wrong registered-name predictions and sent 422 crops for review. That is **91.0% accuracy among accepted answers at 52.5% coverage**, or **47.8% exact matches across the whole validation set**. The remaining error rate is too high for automated dispensing.

## 1. Data and split

The supplied archive had 4,445 labeled training crops and 486 test crops, despite the test directory's name ending in 500. It also contained a test-label CSV. I checked its schema and populated-row count, excluded it from the experiment and did not score test predictions. I found no standalone lexicon. For validation I built the vocabulary from the fitting fold only. The final model uses the full training vocabulary and accepts a replacement lexicon at runtime.

I stripped outer whitespace, collapsed repeated whitespace and folded case. I kept punctuation, word boundaries, digits and strength information. The 1,318 distinct training strings reduced to 1,142 keys. The primary match metric uses these keys. A stricter literal metric after trimming is also provided. The selected model had 353 literal matches out of 889.

All decoded grayscale image hashes were distinct. A preliminary random image split gave 55.2% nearest-neighbor accuracy on gradient features, but some cross-fold images were nearly identical. I replaced this split with connected groups of images sharing a hash or at least 0.85 cosine similarity in centered gradient features. A seed-42 shuffle of groups allocated 3,556 crops to fitting and 889 to validation. No group crossed folds. This reduced the same baseline to 49.7%. The threshold is a duplicate heuristic. Writer and site identifiers were unavailable, so this is not a test of new-writer generalization. Of 4,116 groups, 38 contained differing normalized references. I retained them without relabeling.

The training fold had 986 keys. Of 889 validation crops, **169 had unseen names**. A classifier over fitting labels cannot read those correctly. This validation set was used for model selection. The figures below are development estimates.

## 2. Models and selection

I used the same split and CPU compute for all comparisons. No paid model API was involved.

- **Greedy TrOCR-small-handwritten** decodes up to 24 tokens from a 384 × 384 grayscale crop repeated over three channels. I also tried removing stray outer periods and spaces. This model can generate unseen names. The cleaned variant recovered 20 of 169 unseen targets.
- **HOG** captures local stroke directions. I crop to the ink bounding box, resize to 128 × 48 and use nine orientation bins with 8 × 8 cells and 16 × 16 blocks. I compared nearest-neighbor retrieval with multiclass kernel ridge regression.
- **Frozen TrOCR encoder** pools patch tokens across four left-to-right strips at blocks 8, 11 and 12, preserving some left-to-right structure. Each 1,536-dimensional block is centered using the fitting data and normalized. This gives 4,608 features without training the transformer.
- **Fusion** combines the two normalized views so cosine similarity is 70% transformer and 30% HOG. The fixed weights give the pretrained representation more influence without discarding local stroke detail. With similarity s, the ridge kernel is exp(2(s−1)) + 0.25s. I solve against one-hot names with diagonal regularization 0.1.
- **Decision policies** use the top three candidates. I compared supervised argmax, a contextual-bandit update and a probability cutoff on the supervised head. The scores are out-of-fold trained softmax estimates. They are not guaranteed to be calibrated.

I prioritized mean reward. Correct answers earn 1, wrong registered names cost 4, review costs 0.25, other unrecognized strings cost 1 and malformed output costs 5. A wrong registered name is a proxy for a dangerous substitution. Labels include non-drug terms and spelling variants, so these counts cannot establish actual harm.

| Reader or policy | Correct | Wrong registered | Review | Other errors | Mean reward |
| --- | ---: | ---: | ---: | ---: | ---: |
| Review everything | 0 | 0 | 889 | 0 | −0.250 |
| Most common name | 28 | 861 | 0 | 0 | −3.843 |
| TrOCR greedy | 78 | 9 | 0 | 802 | −1.210 |
| TrOCR cleaned | 134 | 38 | 0 | 717 | −1.182 |
| HOG nearest neighbor | 442 | 447 | 0 | 0 | −1.514 |
| HOG ridge | 459 | 430 | 0 | 0 | −1.418 |
| TrOCR ridge | 523 | 366 | 0 | 0 | −1.058 |
| Fusion ridge | 521 | 368 | 0 | 0 | −1.070 |
| HOG cutoff | 331 | 31 | 527 | 0 | 0.085 |
| TrOCR cutoff | 405 | 45 | 439 | 0 | 0.130 |
| Fusion supervised argmax | 489 | 84 | 316 | 0 | 0.083 |
| Fusion bandit | 436 | 57 | 396 | 0 | 0.123 |
| **Fusion cutoff** | **425** | **42** | **422** | **0** | **0.170** |

TrOCR ridge won on forced-choice exact matches at 58.8%. The selected policy avoided 326 wrong registered guesses relative to forced fusion while losing 96 correct answers. The cutoff follows from comparing 5p − 4 to −0.25. At a substitution penalty of 2, supervised fusion narrowly wins among the fixed policies. At 4 and 8, the fusion cutoff wins. The preferred policy would change with an official scoring rule, mandatory forced choice or a tighter review budget.

## 3. Where it fails

| Training support | Crops | Correct | Wrong registered | Review |
| --- | ---: | ---: | ---: | ---: |
| Unseen | 169 | 0 | 14 | 155 |
| One to four | 181 | 36 | 15 | 130 |
| Five or more | 539 | 389 | 13 | 137 |

On P1168.jpg the model returned Nufw for Nufvw with a top-candidate score of 0.994. On P1248.jpg it returned Don A for Don-A. Both count as errors. The first shows that confidence can fail. The second shows why a curated alias mapping matters. I did not assume that similar strings were equivalent.

## 4. Does reinforcement learning have a signal?

The correct name appeared in the fusion top three on 592 crops. On 71 it ranked second or third. An oracle limited to these actions could obtain 0.582 mean reward by reviewing every miss. That is an upper bound, not a trained result.

For each crop I sampled eight actions from the supervised distribution with seed 42. **476 of 889** had varying rewards and **272** had both a correct and a lower-reward sample. Mean within-crop reward variance computed over all four actions was 1.229. This gives the policy a measurable learning signal. On the 297 crops with no correct candidate, learning can only improve the decision to refer.

I trained the decision head by maximizing the exact expected reward with KL regularization. The bandit increased mean reward by 0.039 over supervised argmax. The paired 95% interval from 2,000 visual-group bootstrap resamples was [−0.008, 0.091]. Against the cutoff, the bandit difference was −0.048 [−0.089, −0.014]. At the same 493 accepted cases, ranking the ridge candidate by supervised confidence made four fewer errors than the bandit. These are exploratory comparisons on the selection set.

**Decision** — Keep the simpler cutoff. Improving retrieval for missing names is a better next experiment than adding policy updates to an unchanged candidate set. See RL.md for the training algorithm, abuse tests and proposed adapter experiment.

## 5. Packaged run

After selection I refit on all 4,445 labeled training crops. I installed the prediction requirements in a fresh Python 3.12 environment and ran the final predictor offline. The feature pass took approximately 120 seconds on CPU. The output contained all 486 test filenames exactly once, with 164 names and 322 review flags. Test coverage was 33.7%, below validation coverage of 52.5%. That difference warrants investigation before deployment. It does not establish test accuracy. No test labels were used to evaluate or adjust this result.
