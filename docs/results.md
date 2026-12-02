**Business findings**

- Delivered orders analysed: **96,470** (Sep 2016 - Aug 2018); **6.8%** arrived after the promised date.
- Late orders average **2.27** stars vs **4.29** for on-time orders; bad reviews (1-2 stars) jump from **9.3%** to **62.4%**.
- Only **3.0%** of customers ordered more than once - retention is the structural weakness.

**Late-delivery model** (LightGBM, chronological 80/20 split, features known at order approval)

| Metric | Baseline (logistic regression) | LightGBM |
|---|---|---|
| ROC-AUC | 0.674 | **0.575** |
| PR-AUC (late rate in test = 3.5%) | 0.067 | **0.048** |

If operations flags the riskiest orders for proactive action:

| Flagged share of orders | Precision | Share of late orders caught (recall) | Lift vs random |
|---|---|---|---|
| top 5% | 6.6% | 9.5% | 1.9x |
| top 10% | 6.0% | 17.1% | 1.7x |
| top 20% | 4.3% | 24.3% | 1.2x |
| top 30% | 3.8% | 32.9% | 1.1x |
