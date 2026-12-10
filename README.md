# Sleep Stage Classification from Single-Channel EEG

This project predicts the sleep stage (Wake, N1, N2, N3 or REM) for every 30-second epoch of a night, using features from a single EEG channel. The predicted nights then feed a Bayesian network that helps decide which sleep-clinic referrals should be seen first.

**Result:** 0.721 macro-F1 in subject-grouped cross-validation and **0.762 on the Kaggle public leaderboard**. The final model uses a conditional random field (CRF) that I implemented from scratch in NumPy.

> Built for FIT5149 (Applied Data Analysis) at Monash University, 2026. The code is coursework, so I keep it private under Monash's academic integrity rules. I'm happy to walk through it on request.

![True vs predicted hypnogram for one night](figures/hypnogram_a.png)
*One night (median score). Top row: the true stages. Middle row: the context-aware baseline, which flickers between stages. Bottom row: the CRF, which smooths the night into consolidated sleep cycles.*

## Highlights

- **Found and measured data leakage.** A random epoch-level split scores 0.731 macro-F1, but holding out whole people drops that to 0.659 on the same features. Every score below comes from 5-fold GroupKFold by subject, so it's measured on people the model has never seen. I also dropped a "calibration code" column that turned out to be a per-person fingerprint.
- **Cleaned the data with physical checks, not column names.** Text errors (`#REF!`, `SENSOR_ERROR`), sentinel codes and impossible negative values become missing. Band powers are rebuilt from the identity *relative power = absolute power / total power*, which caught test rows where one band was inflated by a factor of 1,000.
- **Normalised per night.** One person's deep-sleep delta power can be 14 times another's, so I robust-z-score features within each recording. I also add rolling context windows of 2.5, 7.5 and 20 minutes.
- **Wrote a CRF from scratch.** It's a linear-chain CRF with forward–backward, L-BFGS training, and Viterbi and marginal decoding, all in NumPy. I verified it against finite differences and brute-force enumeration of every path. It's stacked on probabilities from gradient-boosted trees.
- **Built a Bayesian network for clinic triage.** It turns a decoded night into evidence about insomnia and narcolepsy, and compares exact inference (variable elimination) with sampling.

## Data

The training set has 126,118 labelled 30-second epochs from 98 nights of 50 people. The test set has 69,361 epochs from 28 different people. Each epoch is described by 59 features from one EEG channel: band powers, wavelet energies, fractal dimensions, Hjorth parameters and entropies. The data came from a class Kaggle competition and isn't redistributed here.

## Approach

1. Clean the data, robust-scale each recording, and add time of night and rolling context features (238 features in total).
2. **Baseline A:** histogram gradient-boosted trees on single epochs.
3. **Baseline B:** the same model with 20 minutes of surrounding context.
4. **Stacked CRF:** boosted-tree class probabilities as emissions, a learned 5×5 transition matrix, and marginal decoding per night.
5. **Bayesian network:** reasons over the decoded nights to rank referrals.

## Results

Macro-F1 from 5-fold subject-grouped cross-validation:

| Model | Macro-F1 |
|---|---|
| A: boosted trees, single epoch | 0.666 ± 0.025 |
| B: boosted trees, 20-minute context | 0.715 ± 0.028 |
| Stacked CRF (submitted) | 0.721 |
| **Kaggle public leaderboard** | **0.762** |

![Confusion matrix of the submitted model](figures/confusion_matrix_a.png)

![Empirical vs learned stage transitions](figures/transition_matrices.png)
*Left: how often each stage follows another in the real data. Right: the transition scores the CRF learned. They agree closely (Spearman 0.93), and the CRF learned to suppress physiologically implausible jumps such as N3 → REM.*

## What I learned

- **Context and transitions overlap.** Context features and CRF transitions each add about 0.05 macro-F1 on their own, but almost nothing on top of each other. The CRF's real value is a readable transition matrix and coherent nights, not a bigger score.
- **The hardest stage isn't the rarest.** N3 is only 6% of epochs but reaches 0.66 F1. N1 is the hardest stage (about 0.45) because it's a transitional stage. Accuracy (about 0.78) would hide this, which is why macro-F1 is the right metric.
- **A tidy prediction isn't necessarily a correct one.** On the worst night (0.46 macro-F1), the CRF produces a plausible-looking night that still misses the deep sleep.

![Bayesian network for referral triage](figures/bayesian_network.png)

## Tools

Python · NumPy · pandas · scikit-learn · SciPy · NetworkX · Matplotlib

---

**Prayaksha Bendadi** · Master of Data Science, Monash University (graduating July 2027) · Open to data analyst and data scientist roles in Melbourne
