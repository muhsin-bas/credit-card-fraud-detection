# How much money can a fraud model save?

Credit card fraud detection in Python, judged by money saved rather than accuracy.

**In the test period, the models caught 72% of frauds and saved about half of the money that would otherwise be lost.**

## Results

The test period had 56,962 transactions, including 75 frauds worth €7,729.

| | Logistic regression | Boosted trees |
|---|---|---|
| Alerts raised | 80 | 60 |
| Alerts that were real fraud (precision) | 67.5% | 90.0% |
| Frauds caught (recall) | 72.0% | 72.0% |
| PR AUC | 0.696 | 0.795 |
| Money saved | €4,330 (56%) | €3,546 (46%) |

- Both models catch 54 of the 75 frauds. Boosted trees raise far fewer false alarms.
- Logistic regression saves more money, because the frauds it catches are worth more.
- Boosted trees was chosen on the validation data, before the test period was looked at. With only 75 test frauds, neither model is a clear winner.

![Money saved by boosted trees at each probability cutoff](savings.png)

The sharp drop near 0.3 is about €1,000 lost in a single step, so a few expensive frauds can change the result a lot.

## Run it

1. Download `creditcard.csv` from [Kaggle](https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud) (free account) and put it in a folder named `data`.
2. `pip install -r requirements.txt`
3. `python fraud.py`

## Method

- Transactions are split by time: the first 60% train the models, the next 20% choose the cutoff and model, the last 20% are the test.
- Logistic regression is compared with boosted trees.
- Cost = money lost to missed fraud + a review cost for every alert (assumed to be 5).

## Limitations

The dataset covers only two days, most features are anonymized, and the review cost is an assumption.
