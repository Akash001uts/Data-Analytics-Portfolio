# Do stock market anomalies survive publication?

Finance papers keep finding "anomalies": simple rules, like buying cheap stocks and selling expensive ones, that
earned more than they should have in the paper's sample. Hundreds of them have been published. I wanted to know how
many of those returns were real and lasting, and how much went away once the paper was out and investors knew about
it. My [order book project](https://github.com/Akash001uts/orderbook) is about how trades happen within a second;
this one is the opposite end, monthly returns over a hundred years, and it's mostly a statistics problem.

It's also the same theme as the rest of this repo: checking whether a result is as good as it looks. In the health
project the trap was neighbouring areas leaking the answer into a random split. Here it's data snooping (testing
hundreds of rules and reporting the ones that worked) and look-ahead bias (backtesting with information nobody had
at the time).

Every number in the results section below is written by `dap anomalies train` from
`reports/anomalies/results.json`, not typed in by hand, and a test fails if they drift apart.

## The question

When an anomaly is published, how much of its return is still there afterwards, and how much of the difference is
data mining versus investors trading it away? And if you'd tried to invest in published anomalies as they came out,
how would you have done compared with a backtest that knows which ones work?

## How I did it

- **Data:** [Open Source Asset Pricing](https://www.openassetpricing.com/) by Andrew Chen and Tom Zimmermann, which
  rebuilds hundreds of published anomalies from the original papers' rules on US stocks. I use their monthly
  long-short portfolio returns (long the stocks the paper says should do well, short the ones it says should do
  badly), plus their list of each paper's sample years and publication year. `dap anomalies fetch` downloads three
  files from one pinned commit of release 2026.10 and checks each against a SHA256 hash. No returns are committed
  to this repo; `reports/anomalies/signals.csv` only has summary statistics for each signal.
- **Placebos:** the release also has signals that look like anomalies but were never claimed to predict returns.
  I use them as a control group, to see what "significant" looks like when there's nothing there.
- **Three periods per anomaly:** the paper's own sample years, the years after the sample ended but before
  publication, and everything after the publication year. I count the publication year itself as before
  publication, so the "after" period starts the next January.
- **Replication first.** Before measuring any decay, I checked that my in-sample returns and t-stats line up with
  what the papers reported. If they didn't, a "decay" could just be a bad rebuild.
- **Decay regression,** following McLean and Pontiff (2016): each month's return, divided by that anomaly's own
  in-sample average, regressed on a dummy for each of the two later periods, with a fixed effect for each anomaly.
  Only anomalies with a positive in-sample average and a t-stat above 1.96 are scaled, so a near-zero denominator
  can't blow up. The two dummies separate two stories: a drop before publication is mostly the original result
  being partly luck, and the extra drop after publication is what investors learning about it adds.
- **Standard errors:** clustered by month, because anomalies tend to win and lose in the same months, with
  Driscoll-Kraay errors (which also allow for correlation across nearby months) as a check.
- **Robustness:** a calendar-time trend (is it publication, or markets just getting more efficient over time?),
  only the anomalies OSAP rates as clearly replicating, months before 2020 only, without two very thin portfolios,
  and split by how strong the original t-stat was.
- **Factor adjustment:** I took out each anomaly's exposure to six factors (a market proxy, size, value,
  momentum, profitability and investment) and ran the decay regression again on what's left. I built the factors
  from the same pinned release instead of downloading Ken French's, because his files are revised every month and
  my results would shift whenever they were.
- **Multiple testing:** how many signals clear 1.96, the stricter t = 3 bar suggested by Harvey, Liu and Zhu,
  and the Holm, Benjamini-Hochberg and Benjamini-Yekutieli corrections, for anomalies before and after publication
  and for the placebos.
- **Real time against hindsight:** three equal-weighted portfolios, rebalanced monthly.
  - *Hindsight:* every anomaly whose t-stat over the whole 1926 to 2025 sample is above 2, held from its first
    month. This is the backtest you'd build if you didn't think about it.
  - *Same picks, held only after publication:* still chosen with the future, but you can't hold an anomaly
    before anyone wrote about it.
  - *Real time:* each month, every anomaly that's already published and whose t-stat on the months before this one
    (at least 36 of them) is above 2. It never uses OSAP's after-the-fact replication ratings either, because
    those are a hindsight verdict too.
  - Sharpe ratios get intervals from a paired stationary bootstrap: months are resampled in blocks (anomaly returns
    are autocorrelated, so single months would make the intervals too narrow), and all three portfolios are
    resampled on the same blocks, so I can put an interval on the difference.
- **Leakage tests.** A test sets every return from a chosen month on to a huge loss and checks that no real-time
  holding up to that month changes. I made sure it works by putting a leak into the code on purpose (letting the
  rule see the current month's return). The first version of the test missed it, because it only changed months
  *after* the last one it compared, so a rule that peeked one month ahead never saw the change. Other tests check that the replication ratings can't
  change the real-time portfolio, that nothing is held before publication, and that scaling only ever uses
  in-sample months.

## Results ([notebook 01](notebooks/01_anomaly_decay.ipynb))

<!-- results:start (generated by `dap anomalies train` from reports/anomalies/results.json) -->

**Data:** 212 anomalies and 114 placebo signals from Open Source Asset Pricing release 2026.10, monthly from 1926-01 to 2025-12, published between 1973 and 2016. 186 anomalies have a positive in-sample return with t above 1.96, so they go into the scaled regressions.

**Replication:** over each paper's own sample years, my t-stats have a correlation of 0.74 with the 186 t-stats the papers report, and the median ratio of mine to theirs is 0.90. 186 of 212 anomalies (88%) have an in-sample t above 1.96.

**Decay.** Each row regresses monthly returns, divided by the signal's own in-sample mean, on two dummies with a fixed effect for each signal. A coefficient of -0.50 means returns were half their in-sample level. t-stats are clustered by month; DK is Driscoll-Kraay with 12 lags.

| Version | Signals | After the sample, before publication | After publication |
| --- | ---: | --- | --- |
| Main estimate | 186 | -0.26 (t -2.5; DK -2.3) | -0.54 (t -6.7; DK -5.5) |
| With a calendar-time trend | 186 | -0.23 (t -2.3; DK -2.1) | -0.50 (t -4.5; DK -3.7) |
| Only signals OSAP rates as clearly replicating | 162 | -0.29 (t -2.5; DK -2.3) | -0.55 (t -6.5; DK -5.5) |
| Months before 2020 only | 186 | -0.26 (t -2.5; DK -2.3) | -0.57 (t -7.1; DK -6.5) |
| Without the thin portfolios | 184 | -0.26 (t -2.5; DK -2.3) | -0.56 (t -6.9; DK -5.7) |
| In-sample t of 3 or more | 123 | -0.32 (t -3.5; DK -3.2) | -0.57 (t -6.5; DK -5.0) |
| In-sample t below 3 | 63 | -0.14 (t -0.7; DK -0.7) | -0.50 (t -4.9; DK -4.4) |
| Factor-adjusted alphas (from 1963-07) | 136 | -0.38 (t -6.1; DK -5.2) | -0.55 (t -8.5; DK -8.2) |

So after publication the average anomaly earned 54% less than in its original sample, and 26% less in the years between the sample ending and the paper coming out. The calendar trend is -0.015 of the in-sample return a decade (t -0.5). Unscaled, on all 212 anomalies, the drop after publication is 0.37 percentage points a month (t -6.7). The factor model is a market proxy plus size, value, momentum, profitability and investment, all built from the same release; 136 anomalies have a significant positive alpha in-sample.

**Survival:** of 185 scaled anomalies with at least 24 months after publication, the median keeps 38% of its in-sample return (quartiles 13% and 67%), and 26 have a negative average after publication.

**Multiple testing** (number of signals passing each bar; the corrections use alpha = 0.05 and count only positive t-stats):

| Group | Signals | t > 1.96 | t > 3 | Holm | Benjamini-Hochberg | Benjamini-Yekutieli |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Anomalies, in the paper's sample | 212 | 186 | 123 | 95 | 182 | 144 |
| Anomalies, after publication | 211 | 54 | 24 | 9 | 34 | 14 |
| Placebos, in the paper's sample | 114 | 41 | 28 | 23 | 35 | 29 |

**Real time against hindsight**, 1987-01 to 2025-12 (468 months), equal-weighted, before trading costs. Intervals are 95% paired stationary bootstrap intervals (2,000 resamples, mean block 12 months).

| Portfolio | Mean (% a month) | SD | Sharpe ratio (95% interval) | Signals held, average |
| --- | ---: | ---: | --- | ---: |
| Hindsight (picked with the full sample, held from the start) | 0.54 | 1.01 | 1.85 (1.53 to 2.37) | 169 |
| Same picks, held only after publication | 0.50 | 1.57 | 1.11 (0.81 to 1.52) | 91 |
| Real time (published, trailing t above 2) | 0.47 | 1.54 | 1.07 (0.79 to 1.49) | 92 |

Differences in Sharpe ratio (same resampled months):

- Hindsight minus same picks, held only after publication: 0.745 (0.294 to 1.318)
- Hindsight minus real time: 0.781 (0.329 to 1.356)
- Same picks, held only after publication minus real time: 0.036 (0.004 to 0.070)

<!-- results:end -->

![Average scaled return by year relative to publication, with the regression estimate for the years after publication](../../reports/anomalies/figures/02_event_time.png)

![Growth of $1 in the hindsight, published-only and real-time portfolios](../../reports/anomalies/figures/05_realtime.png)

## What I found

- **The data is trustworthy enough to use.** My in-sample t-stats track the papers' own closely, and most are a bit
  smaller than reported, which is what you'd expect when someone else rebuilds a published result.
- **Anomalies lose about half their return after publication,** close to McLean and Pontiff's 58%. Some of the
  drop is already there before publication, which looks like the original results were partly luck. The rest
  arrives once the paper is out.
- **It isn't just markets getting more efficient over time.** Adding a calendar trend only shrinks the
  publication effect a little, and the trend itself is close to zero. It also holds for the clearly replicating anomalies
  only, before 2020, and without the thin portfolios.
- **Stronger anomalies decay the same way.** The ones with an in-sample t of 3 or more lose about as much after
  publication as the weaker ones. The weaker ones show almost no drop before publication, but their estimate there
  is very noisy.
- **It isn't known factors in disguise.** With size, value, momentum, profitability and investment taken out, the
  drop after publication is about the same, and the t-stat is even larger, because the factors soak up a lot of
  the month-to-month noise.
- **Most anomalies stop being significant once published.** Only a minority still clear 1.96 afterwards,
  and only a handful survive the strictest corrections. The placebos are a good reality check: a lot of them
  clear 1.96 in the papers' sample years too, which shows how easy it is to find "significant" results if you
  look at enough signals.
- **Two portfolios are too thin to trust.** `IO_ShortInterest` and `DivOmit` hold only a few stocks a side, and
  `IO_ShortInterest` earns a huge average after publication that's mostly noise. Leaving them out barely changes
  the regression, but they'd dominate any chart of individual anomalies, so figure 04 marks them separately.
- **The hindsight backtest looks much better than real time, but not for the reason I expected.** I thought
  picking winners with the future would be the big cheat. It barely matters: almost every anomaly passes the
  full-sample filter, so the "same picks, held after publication" portfolio and the real-time one end up nearly
  the same, and their Sharpe ratios differ by only a few hundredths. Nearly all of the gap comes from holding
  anomalies *before* they were published, when nobody could have known about them. But it's mostly breadth, not
  extra return: the hindsight portfolio holds well over a hundred anomalies from day one, while the published-only
  ones start with a handful, so it's far less volatile. Its average return is only a little higher, and with the
  published-only portfolio's volatility its Sharpe ratio would be only a little higher too.
- **Even the real-time portfolio looks good,** but that's before trading costs, and many anomalies trade small,
  expensive stocks. I wouldn't read its Sharpe ratio as something you could actually earn.

## What I learnt

- **Test that your leakage test can fail.** My first look-ahead test passed against code that leaked, because it
  only changed returns after the last month it checked, one month too late to catch a rule that peeks at the
  current month. I only found that out by breaking the code on purpose.
- **Old dates can break code in quiet ways.** statsmodels' clustered errors failed because months before 1970
  turn into negative numbers when you convert them to integers, so I switched to plain group codes.
- **Pin the data even when it's "just a download".** Building the factors from the same pinned release, instead
  of a file that's revised every month, means anyone re-running this gets exactly my numbers.
- **The interesting result was the one I didn't predict.** I set up the hindsight comparison expecting stock
  picking with the future to be the problem, and it turned out to be timing, and mostly through how many
  anomalies the backtest could hold at once.

## Limitations

- **Survivor selection.** The anomalies here are ones that got published and that OSAP chose to rebuild. Rules
  that were tried and never published aren't in the data at all, so the in-sample results are, if anything,
  better than the whole population of rules people tested.
- **No trading costs,** and only equal-weighted long-short portfolios (OSAP's standard ones). I planned a
  value-weighted check and didn't do it: it needs another file from the release. Value weighting usually makes
  anomalies weaker, because the effects are strongest in small stocks.
- **The factor model is a proxy.** The market factor is an equal-weighted average of OSAP's size portfolios,
  without subtracting a risk-free rate (the release doesn't include one), and the other factors are OSAP's own
  versions of the size, book-to-market, momentum, operating profitability and asset growth anomalies. They start in
  1963, so the factor-adjusted results cover fewer months and fewer anomalies.
- **The hindsight comparison mixes timing with breadth.** Holding anomalies before publication also means holding
  many more of them at once, so the Sharpe gap overstates what knowing about them early is worth on its own.
- **Publication timing is by year.** A paper published in December and one published in January are treated the
  same, and working papers often circulate for years before publication, so some "before publication" months
  weren't really before people knew.
- **US stocks only.** It says nothing about whether the same anomalies decay in other markets.

## Run it

```
uv run dap anomalies fetch     # about 27 MB from Hugging Face, checked against pinned hashes
uv run dap anomalies train     # every analysis, results.json, signals.csv, the figures and this README's numbers
```

The whole run takes about a minute on a laptop, most of it the bootstrap.

## Credits and licence

The data is from Andrew Y. Chen and Tom Zimmermann, "Open Source Cross-Sectional Asset Pricing", *Critical Finance
Review* (2022), release 2026.10 from [openassetpricing.com](https://www.openassetpricing.com/), used under
CC BY 4.0. The decay regression follows R. David McLean and Jeffrey Pontiff, "Does Academic Research Destroy Stock
Return Predictability?", *Journal of Finance* (2016). The t = 3 bar is from Campbell Harvey, Yan Liu and Heqing Zhu,
"... and the Cross-Section of Expected Returns", *Review of Financial Studies* (2016). My code is MIT licensed.
