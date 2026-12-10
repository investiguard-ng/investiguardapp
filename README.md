# InvestiGuard NG 🛡️

A Streamlit app that checks Nigerian investment messages (WhatsApp, Facebook, Telegram, SMS) for signs of Ponzi and investment scams. TechCrush AI/ML bootcamp capstone project.

## How it works
1. **Text model:** TF-IDF character n-grams (3–5) + Logistic Regression (`class_weight="balanced"`), trained on message text only.
2. **Warning signs:** plain-language checks for "double your money", payouts within minutes or hours, guaranteed returns, "message the admin", referral rewards, payment to personal accounts, "I got paid" testimonies, pressure to act fast, and use of famous names.
3. **Regulator check:** flags names that appear in EFCC (11 Mar 2025) and SEC Nigeria public warnings (`blocklist.csv`).

The app trains the model when it starts. Training takes about a second, and doing it this way avoids scikit-learn version clashes with a saved `.joblib` file.

## Data
| File | Rows | Use |
|---|---|---|
| `nigerian_ponzi_dataset_deduplicated.csv` | 388 (298 scam, 90 legit) | Training. Synthetic messages generated with an LLM from real examples, with duplicates removed. |
| `test_set_real.csv` | 99 (72 scam, 27 legit) | Testing only. Real messages from Africa Check, Dubawa, FactCheckHub, Stop Arnaque 237 (CC BY 4.0) and the Meta Ad Library. |
| `blocklist.csv` | 78 names | Names from EFCC and SEC Nigeria public warnings, with sources. |

## Results on the 99 real messages
| | Accuracy | Legit correct | Scams caught |
|---|---|---|---|
| Text model only | 68% (ROC-AUC 0.80) | 22 / 27 | 45 / 72 |
| Full app (model + warning signs + regulator check) | 73% | 22 / 27 | 50 / 72 |

The warning-sign rules were written after looking at real scam messages, so the full-app figure is slightly optimistic.

**Leakage finding:** an earlier version used structured columns (`sec_registered`, `guaranteed_returns`, …). It scored 100% on synthetic data but recognised only 1 of 27 real legitimate adverts, because those columns perfectly matched the label in the synthetic data. We removed them.

**Main limitation:** the model misses about a third of real scams, mostly fake news-page posts and "I invested and got paid" stories, because these look different from the synthetic training data. More real messages, especially WhatsApp ones, would close the gap.

## Run locally
```bash
pip install -r requirements.txt
streamlit run app.py
```

## Deploy on Streamlit Community Cloud
1. Push `app.py`, `requirements.txt`, `blocklist.csv` and both CSVs to the **root** of a public GitHub repo.
2. Go to https://share.streamlit.io, sign in with GitHub, click **Create app**.
3. Choose the repo and branch, set the main file to `app.py`, then click **Deploy**.

## Disclaimer
This tool gives a risk estimate, not legal or financial advice. Always verify a company on the SEC Nigeria register before investing.
