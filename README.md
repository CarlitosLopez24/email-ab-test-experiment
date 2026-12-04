# Email Marketing A/B/n Test: Which Campaign Is Worth Sending?

**Portfolio case study · Carlos Eduardo López Urbais · December 2026** · [Versión en español](README.es.md)

Analysis of a real randomized experiment with **64,000 retail customers**: one third received an email featuring
men's merchandise, one third an email featuring women's merchandise, and one third no email (control). The goal is
to decide which campaign to send, to whom, and whether it pays off, with a pre-defined analysis plan and honest
statistics.

**Stack:** Python · pandas · SciPy · statsmodels · matplotlib

## Key results

| | |
|---|---|
| Randomization check | No sample ratio mismatch (χ² p = 0.90); all covariates balanced (max \|SMD\| = 0.014; joint LR test p = 0.89) |
| Men's email vs control | Conversion **0.57% → 1.25%** (+0.68 pp, 95% CI 0.50 to 0.86, Holm-adjusted p < 0.001); spend per customer **US$0.65 → US$1.42** (+US$0.77, bootstrap 95% CI 0.49 to 1.05) |
| Women's email vs control | Conversion +0.31 pp (95% CI 0.15 to 0.47); spend +US$0.42 per customer (95% CI 0.17 to 0.69) |
| Men's vs women's email | Men's email wins head to head: +0.37 pp conversion (Holm p < 0.001) and +US$0.35 spend per customer (p = 0.03) |
| Statistical power | ~21,300 customers per arm detect a +0.24 pp conversion lift with 80% power at the strictest Holm alpha |
| Segment finding (exploratory) | The women's email does **not** move conversion among customers who only bought men's items (+0.06 pp, CI −0.15 to 0.28); the men's email works in every segment (interaction p = 0.008) |
| Business impact | Men's email: **+US$770 revenue per 1,000 emails**; US$211 to US$380 extra gross profit per 1,000 under the margin and cost assumptions below |
| Recommendation | Send the men's email to the whole base; never send the women's email to customers who only buy men's items; confirm with a targeting test |

## 1. Business problem

Every email campaign has a cost: production, sending and, above all, the risk of tiring customers. A retailer
ran two campaigns against a no-email control and needs to know:

1. Does either campaign increase purchases compared with sending nothing? (primary metric: conversion)
2. Which of the two works better?
3. How much incremental revenue does it bring per 1,000 emails, and under which assumptions is it profitable?
4. Does the effect depend on the type of customer? (exploratory)

## 2. Data

**MineThatData E-Mail Analytics and Data Mining Challenge** (Kevin Hillstrom, 2008) [1]: 64,000 customers who
purchased within the last twelve months, randomly assigned in equal thirds. Results were tracked for two weeks
after the email.

| Column | Description |
|---|---|
| `recency` | Months since last purchase |
| `history`, `history_segment` | Dollars spent in the past year (value and bucket) |
| `mens`, `womens` | 1 if the customer bought men's / women's merchandise in the past year |
| `zip_code`, `newbie`, `channel` | Urban/Suburban/Rural; new customer in the past year; purchase channel |
| `segment` | Treatment: Mens E-Mail, Womens E-Mail, No E-Mail |
| `visit`, `conversion`, `spend` | Outcomes in the two weeks after the email |

**Data QA.** No missing values; every purchase has a visit and positive spend; spend is capped at US$499 in the
source; one label typo ("Surburban") corrected.

## 3. Analysis plan (defined before looking at outcomes)

- **Randomization:** sample ratio mismatch test and covariate balance (standardized mean differences plus a joint
  multinomial likelihood-ratio test).
- **Metrics:** conversion (primary), visit and spend per customer (secondary). Intention-to-treat: everyone
  assigned to an arm counts, whether they opened the email or not.
- **Comparisons:** men's vs control, women's vs control and men's vs women's, with **Holm correction** within each
  metric.
- **Inference:** two-proportion z-tests with 95% confidence intervals; for spend (mostly zeros and heavily skewed),
  Welch's t-test plus a **bootstrap** confidence interval (4,000 resamples).
- **Power:** minimum detectable effect for the sample we have and the sample needed for smaller effects.
- **Variance reduction:** regression adjustment with pre-experiment covariates (the idea behind CUPED).
- **Heterogeneity:** effects by purchase history, reported as exploratory.

## 4. Results

![Results by arm](figs/fig03_results_by_arm.png)

| Metric | Comparison | Treatment | Reference | Difference (95% CI) | Relative lift | Holm p |
|---|---|---|---|---|---|---|
| Conversion | Men's vs control | 1.25% | 0.57% | +0.68 pp (0.50 to 0.86) | +119% | < 0.001 |
| Conversion | Women's vs control | 0.88% | 0.57% | +0.31 pp (0.15 to 0.47) | +54% | < 0.001 |
| Conversion | Men's vs women's | 1.25% | 0.88% | +0.37 pp (0.17 to 0.56) | +42% | < 0.001 |
| Visit | Men's vs control | 18.3% | 10.6% | +7.7 pp (7.0 to 8.3) | +72% | < 0.001 |
| Visit | Women's vs control | 15.1% | 10.6% | +4.5 pp (3.9 to 5.2) | +43% | < 0.001 |
| Spend / customer | Men's vs control | US$1.42 | US$0.65 | +US$0.77 (0.49 to 1.05) | +118% | < 0.001 |
| Spend / customer | Women's vs control | US$1.08 | US$0.65 | +US$0.42 (0.17 to 0.69) | +65% | 0.002 |
| Spend / customer | Men's vs women's | US$1.42 | US$1.08 | +US$0.35 (0.04 to 0.66) | +32% | 0.03 |

**Power.** With 21,306 customers per arm and a 0.57% baseline conversion, the experiment detects a +0.24 pp lift
(+41% relative) with 80% power at the strictest Holm alpha (0.05/3). Detecting a +0.1 pp lift would have needed
about 129,000 customers per arm.

![Power curve](figs/fig02_power.png)

**Regression adjustment.** Adjusting for recency, past spend, product history, channel and location leaves the
effects unchanged, as expected in a well-randomized test, but reduces variance by only about 0.2%: past-year
behavior barely predicts a purchase in a two-week window. CUPED-style adjustment only pays off when the covariate
correlates strongly with the experiment metric.

## 5. Who should get which email? (exploratory)

![Effects by purchase history](figs/fig04_heterogeneity.png)

- **Customers who only bought men's items:** the men's email lifts conversion by +0.60 pp; the women's email does
  nothing measurable (+0.06 pp, CI −0.15 to 0.28).
- **Customers who only bought women's items:** both emails work about the same (+0.57 pp and +0.51 pp).
- **Customers who bought both:** the men's email has the largest lift (+1.50 pp), on a smaller sample (~2,100 per
  arm).

The difference across segments is significant for conversion (Wald interaction test p = 0.008) but not for spend
(p = 0.14). These are post-hoc subgroup results: they suggest a targeting rule, but that rule should be confirmed
with its own experiment before rolling it out.

## 6. Business impact

The data has no margin or sending cost, so the scenarios below make those two **assumptions** explicit:
gross margin of 30% or 50%, and US$5 or US$20 per 1,000 emails sent.

| Campaign | Extra revenue per 1,000 emails | Extra gross profit per 1,000 emails (range across scenarios) |
|---|---|---|
| Men's email | US$770 (CI 490 to 1,052) | US$211 to US$380 |
| Women's email | US$424 (CI 173 to 690) | US$107 to US$207 |

Even at the lower end of the confidence interval and the least favorable scenario (30% margin, US$20 per 1,000),
both campaigns stay profitable: US$127 and US$32 per 1,000 emails respectively.

## 7. Recommendation

1. **Send the men's email to the whole base.** It wins on every metric, against both the control and the women's
   email, and it works in every customer segment.
2. **Do not send the women's email to customers who only buy men's items:** it costs the send and moves nothing.
3. **Next experiment:** test a targeting rule (men's email for everyone vs. a matched email by purchase history)
   against the current winner, with conversion as the primary metric and the sample size from the power analysis.

## 8. Limitations

- Data from 2008, from a single retailer; effects in other markets or channels may differ.
- Two-week window: the analysis cannot see long-term effects such as unsubscribes or customer fatigue.
- Spend is capped at US$499 in the source, which understates large orders.
- Margin and sending cost are assumptions, not data.
- Segment results are exploratory and need confirmation.

## Repository structure

```
├── README.md                          this report (English)
├── README.es.md                       Spanish version
├── notebooks/email_ab_test.ipynb      end-to-end analysis (comments in Spanish)
├── data/hillstrom_email_experiment.csv  MineThatData dataset (64,000 rows)
├── figs/                              figures generated by the notebook
├── results/                           effect tables and summary.json generated by the notebook
├── src/build_notebook.py              script that builds the notebook
└── requirements.txt
```

## Reproduce

```bash
pip install -r requirements.txt
jupyter nbconvert --to notebook --execute --inplace notebooks/email_ab_test.ipynb
```

Runs end to end in under a minute with a fixed random seed (42).

## References

[1] K. Hillstrom, "The MineThatData E-Mail Analytics And Data Mining Challenge," MineThatData blog, March 20, 2008.
https://blog.minethatdata.com/2008/03/minethatdata-e-mail-analytics-and-data.html
