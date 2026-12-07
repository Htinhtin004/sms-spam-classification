# Spam or Ham? SMS Classification with Naïve Bayes

This project builds a spam filter for SMS messages from scratch using NumPy. It compares two Naïve Bayes models: **Bernoulli**, which records whether each word is present, and **Multinomial**, which counts how often each word occurs. It also derives the Bayesian estimates both models rely on.

The full analysis is in [`Spam_Classification.ipynb`](Spam_Classification.ipynb).

## Results

Both models were tested on the same held-out set of 1,109 messages (150 spam) with a 0.5 threshold:

| Model | Accuracy | Spam caught (sensitivity) | False alarms (FPR) | ROC AUC |
|---|---|---|---|---|
| Bernoulli NB | 0.972 | 121 / 150 (80.7%) | 2 / 959 (0.2%) | **0.993** |
| Multinomial NB | **0.985** | **140 / 150 (93.3%)** | 7 / 959 (0.7%) | 0.972 |

- **Multinomial wins at the 0.5 threshold.** It catches 19 more spam messages but flags 5 more legitimate ones.
- **Bernoulli ranks messages better overall** (higher AUC). The spam it misses still scores above about 95% of legitimate messages, so a lower threshold would recover most of it. Multinomial's errors are fewer but more extreme.
- **Which model is better depends on the cost of each error.** To catch the most spam, use Multinomial. To avoid blocking real messages, use Bernoulli.

## Contents

| Section | Topic |
|---|---|
| 1 | Bernoulli likelihood, maximum-likelihood estimate, Beta prior and posterior, derivations of the posterior mode and mean |
| 2 | Building the vocabulary and encoding each message as a binary word-presence vector |
| 3 | Stratified 80/20 train/test split that keeps identical messages together to avoid leakage |
| 4 | Bernoulli Naïve Bayes: class priors, smoothed word probabilities, posterior probabilities, confusion matrix, ROC curve, why smoothing matters |
| 5 | Multinomial Naïve Bayes: likelihood and ML derivation (Lagrange multiplier), Dirichlet smoothing, comparison with Bernoulli |
| Discussion | Where each model's errors fall, limitations, and how to choose between the models |

Both classifiers are implemented by hand in NumPy, with log-probabilities for numerical stability. scikit-learn is used only for the split and the evaluation metrics.

## Data

`SMSSpamCollection_cleaned.csv` is a cleaned, tab-separated version of the **SMS Spam Collection**. It has 5,572 messages (4,825 ham and 747 spam) in two columns, `Label` and `SMS`, with text lowercased and punctuation removed.

> Almeida, T., & Hidalgo, J. (2011). *SMS Spam Collection* [Dataset]. UCI Machine Learning Repository. https://doi.org/10.24432/C5CC84

## How to run

```bash
git clone https://github.com/Htinhtin004/sms-spam-classification.git
cd sms-spam-classification
pip install -r requirements.txt
jupyter notebook Spam_Classification.ipynb
```

Keep `SMSSpamCollection_cleaned.csv` in the same folder as the notebook.

## Tools

Python 3, NumPy, SciPy, Matplotlib, scikit-learn.

## References

- Manning, C. D., Raghavan, P., & Schütze, H. (2008). *Introduction to Information Retrieval*, ch. 13. Cambridge University Press.
- McCallum, A., & Nigam, K. (1998). A comparison of event models for Naive Bayes text classification. *AAAI-98 Workshop on Learning for Text Categorization*.
