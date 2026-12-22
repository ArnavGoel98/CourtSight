# CourtSight

**Forecasting the backlog of India's district courts, and checking the forecasts against what actually happened.**

India's district and subordinate courts held **4.77 crore (47.7 million) pending cases** on 31 December 2025. CourtSight
models where that backlog comes from and where it is heading, using 80.8 million individual court records and the
official figures the Ministry of Law & Justice reports to Parliament. Every claim below is reproducible from this repo,
and the weaker results are reported alongside the strong ones.

**Project site:** https://arnavgoel98.github.io/CourtSight/ (interactive charts of every result below) ·
**[Case time calculator](https://arnavgoel98.github.io/CourtSight/calculator.html)**
([हिन्दी में](https://arnavgoel98.github.io/CourtSight/calculator-hi.html)) ·
**[District rankings](https://arnavgoel98.github.io/CourtSight/districts.html)** (sort, filter, download CSV) ·
**[District map](https://arnavgoel98.github.io/CourtSight/map.html)** ·
**[A page for every district](https://arnavgoel98.github.io/CourtSight/d/index.html)** (and a [JSON API](https://arnavgoel98.github.io/CourtSight/api/v1/index.json)) ·
**[The main finding in one minute](https://arnavgoel98.github.io/CourtSight/why.html)** ·
**[Press kit](https://arnavgoel98.github.io/CourtSight/press.html)** ·
**[Working paper](https://arnavgoel98.github.io/CourtSight/paper.html)** ([PDF](docs/courtsight-paper.pdf))

## Results

### 1. COVID left India's district courts about 48 lakh cases behind
![COVID excess backlog](results/ddl_2010_2018/charts/covid_excess.png)

At the end of 2021, the courts held **48 lakh (4.8 million) more pending cases** than each state's pre-pandemic trend
implies (range 32–70 lakh). That is about **one in every eight pending cases**. The trend is corrected by its own
error in pre-COVID backtests, and the range spans that observed error rather than a model of it. By 2024 the gap can
no longer be told apart from the trend. The method attributes the whole departure from trend to the pandemic years;
the flows below show why most of it is the court closures.

The official flows show where it came from. In 2020 the courts disposed of **92 lakh cases, less than half the
2017–19 average of 1.91 crore**. Over 2020–21 they disposed of about **1.2 crore fewer cases than normal**, while new
filings fell by about 60 lakh, which offset half the shortfall. Measured this second way against a flat 2017–19
baseline, the net addition is about 61 lakh. That is consistent with the trend method, which also allows for growth.
Code: [`covid_excess.py`](covid_excess.py); results: [`results/covid_excess/`](results/covid_excess/).

### 2. A forecast for 31 December 2026, locked before the outcome exists
**4.93 crore pending cases** nationally (range 4.78–5.07 crore), with a forecast for every state. Five methods were
backtested on every non-COVID year. The selection rule was written into the code before the backtest ran, and the
scoring rule is committed in [`PROTOCOL_2026.md`](results/forecast_2026/PROTOCOL_2026.md). When the Ministry publishes
the 31.12.2026 figures, [`grade_2026.py`](grade_2026.py) scores the forecast in one command. Until then the result is
open. A review after locking found weaknesses, notably that the state ranges are too narrow for small states and
too wide for large ones. They are recorded in an addendum rather than fixed, and a test fails if the locked files
change.

### 3. At today's pace, India's backlog is never cleared
Over 2023–2025 the national backlog grew by about **13 lakh cases a year**. Clearing it within ten years would take
about **61 lakh extra disposals every year**, roughly a third more than the courts disposed of in 2021. 25 of 34
states and union territories are still growing; Delhi (+14.5% a year) and West Bengal (+14%) fastest. Kerala, where
the backlog is falling, would clear it in about 33 years. Code: [`backlog_clock.py`](backlog_clock.py); every state:
[`results/backlog_clock/states.csv`](results/backlog_clock/states.csv).

### 4. How long a case takes, in every district
Survival analysis on all 80.8 million cases. Cases still pending when the data was collected count as undecided up to
the month their own district's records end, and cases filed before a district's eCourts records became complete are counted
only from that date, and districts whose records hold almost no decisions are withheld (see
[the audit](#auditing-our-own-results)). A civil case filed in 2010–2018 took a median **18 months** to decide and a
criminal case **7 months**, but about **1 in 6 of either was still pending after 5 years**. Across districts the median ranges from under a month to over 9 years. By case type: bail applications are
decided almost at once (median **0 months**), divorce and family cases take a median **12 months**, motor-accident
claims **19 months**, sessions trials **20 months**, cheque-bounce (NI Act s.138) cases **20 months**, and **ordinary
civil suits 29 months, with 26% still pending after 5 years**. Results for 599 districts and 8 special courts × 10
case types (14 more withheld), with names and 90% rank ranges:
[`results/time_to_decision/by_district_case_type.csv`](results/time_to_decision/by_district_case_type.csv),
[`results/audit/rank_intervals.csv`](results/audit/rank_intervals.csv).

**The usual numbers understate delay.** On the same complete records (cases filed once their district's records were
complete), decided civil suits took a median of 13 months, the way delay is often quoted; Kaplan–Meier on exactly the
same cases, counting those still waiting, gives 28. Magistrate criminal cases: 2 against 7
(`national_decided_only_case_type.csv`).

**Try it:** [`docs/calculator.html`](docs/calculator.html), a "how long will my case take?" page with the full
survival curve for every district and case type, next to the national curve and the state's other districts. It
also answers "my case has already waited three years; what happened to cases like it?" (for example, of civil suits
in Pune still pending after 3 years, about 1 in 7 were decided in the following year).

![Civil suits still pending after 3 years, by district](docs/map-civil-suits.svg)

The slowest fifth of districts for civil suits clusters in the east: 23 of Bihar's 30 ranked districts are in it. The
[interactive map](https://arnavgoel98.github.io/CourtSight/map.html) covers every case type and measure, and has a
layer showing where the records themselves are thin. Shapes are 2011 Census districts (DataMeet, CC BY 4.0); districts
created later are pooled with their parent, and the hand-checked crosswalk is in
[`sources/map_crosswalk.csv`](sources/map_crosswalk.csv) (`make_map.py`).

**Every district has its own page** ([`district_pages.py`](district_pages.py), e.g.
[Pune](https://arnavgoel98.github.io/CourtSight/d/maharashtra/pune.html)): every case type against India, a
survival chart, a locator map, and the caveats that apply to that district (when its records became complete, its
state's coverage of official filings, rank uncertainty). Pages work without JavaScript, so
search engines can read them. The same figures are a static JSON API (`docs/api/v1/`), and an embeddable card
(`embed.html`) lets a news site show any district.

### 5. 12.7 crore case-years of waiting
The 80.8 million cases filed in 2010–2018 spent a combined **12.7 crore case-years** undecided, counting up to the
month each district's records end. The **2.3 crore** still pending then had already waited **6.0 crore case-years**,
and that clock was still running: the typical pending case was **2.0 years** old, **35%** were older than 3 years and
**16%** older than 5. These are lower bounds, since cases filed before 2010 are not in the data
(`waiting_years.py`, [`results/waiting_years/`](results/waiting_years/)).

### 6. Slow districts are not explained by caseload (correlation, not cause)
The share of civil cases still pending after 3 years ranges from **16%** in the fastest tenth of districts to **47%**
in the slowest. Across 570 districts, busier courtrooms are not slower: holding district size fixed, caseload per
courtroom makes no clear difference (−1.3 points per SD, 95% interval −2.8 to +0.2). Longer judge tenure goes with
faster courts (−1.8 points per SD), and larger districts (+2.6) and a heavier criminal docket (+2.0) with slower civil
cases. Together these explain only **10%** of the variation; most of what makes a district slow is not in these
features (section 7 adds hearing gaps; `district_drivers.py`,
[`results/district_drivers/`](results/district_drivers/)).

### 7. Where cases get stuck, and how far apart hearings are
Of the 2.13 crore cases pending when the data was collected, **18% were next listed for summons, notices, warrants or
process**, the court still trying to get a party there, and another 19% for "appearance", which can be a routine date.
Evidence accounted for 22% and arguments and judgment for 10%. A pending case's next hearing was set a typical **60
days** after its last one, and **districts that space hearings further apart are slower**: 36% of criminal cases were
still pending after 3 years in the fifth of districts with the longest gaps, against 14% in the fifth with the
shortest (civil: 37% against 27%). Unlike caseload per courtroom, this holds with caseload, size, case mix and judge
tenure held fixed (+8.9 points of criminal cases pending per SD, +4.7 civil), with every district given the same stage
mix, and within states (ρ = 0.42 criminal, 0.33 civil). The obvious objection is that districts with older pending
cases both space hearings out and look slow. Holding the mean age of the pending stock fixed too, the criminal
association shrinks but holds (+5.2 per SD, 95% interval 3.9–6.4); the civil one mostly does not (+1.0, 0.1–1.9).
Mizoram is left out because its hearing records look stale. These are district averages, so they say nothing about any
single case, and they are correlations: congested courts may space hearings out. The purpose labels are free text;
what each group holds is published (`hearings.py`, [`results/hearings/`](results/hearings/)).

### 8. What a change of judge costs a courtroom: no reliable estimate (a negative result)
[`judge_transfer.py`](judge_transfer.py) compares courtroom disposals around 11,142 judge handovers (447 districts)
with courtrooms in the same district that had no change. On synthetic data it recovers a planted 30% drop. On the
real data it finds disposals about **10% lower for a year** after a handover, **but a placebo test fails**: moving
every handover 18 or 30 months *earlier*, to dates when no judge changed, gives almost the same drop (−8.5% and
−7.0%), and the decline is already visible before the true date. So the design is picking up courtrooms that were
slowing down anyway, not the cost of the change itself. Only 42% of judge-months also show disposals under the
same court number, so courtroom matching is weak. We report this as no reliable estimate rather than publish the
−10%. Details: [`results/judge_transfer/summary.json`](results/judge_transfer/summary.json).

### 9. A district-level model on 80.8 million cases, graded honestly
- **Model:** quantile models (best case, median, worst case) of each district's 12-month backlog growth and clearance
  ratio (disposals ÷ filings). They are built from every case's filing and decision dates in Development Data Lab's
  eCourts data: 632 districts, 2010–2018.
- **Tested on years it never saw (2016 and 2017):** the median forecasts beat the strongest simple forecast by
  **12–25%**. The range comes from resampling whole High Courts.
- **Graded against official 2019 figures** (forecasts saved before the outcome was looked at): at state level the model
  **matches simple forecasts built from the official series but does not beat them**.
- **The model first looked 30% better.** That was against a trend benchmark that flattered it; it was caught and
  corrected, and both comparisons are published ([`RESULTS.md`](results/ddl_2010_2018/RESULTS.md)).

![2019 graded](results/ddl_2010_2018/charts/graded_2019.png)

## Auditing our own results
We looked for ways the data could mislead (`data_audit.py`, [`results/audit/`](results/audit/)). Every error found in
the published figures, and what it changed, is listed in [`CORRECTIONS.md`](CORRECTIONS.md). A second, separately written
calculation of every time-to-decision figure, written without the analysis code, runs in CI
(`tests/test_independent.py`).
- **Digitisation (fixed).** Recorded filings triple from 2010 to 2018, far faster than real filings, because eCourts
  reached districts at different times and cases already decided by then were mostly never entered. Among 2010
  filings, 16% of those filed before their district's records became complete were decided within a year, against
  42% of those filed after: the early records are the slow survivors. Every estimate now uses delayed entry from each
  district's completeness month. Nationally the effect is modest (civil suits 32 → 29 months), but 1,069 of 4,293
  district results moved by more than 5 points and one district moved 276 places in the civil-suit ranking.
  Completeness threshold 30–70%: civil-suit median 28–30 months.
- **Districts that never recorded decisions (fixed).** Filings alone can look complete while decisions are missing.
  In 14 court units, including Gaya, Muzaffarpur, Bhojpur and Vaishali in Bihar and Chandauli in Uttar Pradesh, the
  records hold almost no decisions before 2018 (Gaya: 33 in 2010–2017, 7,969 in 2018), so every case looked stuck,
  and **the previous version of the map listed them as the slowest districts in India**. Completeness now also
  requires recorded decisions of at least 20% of filings in every six-month window; units that never pass are
  withheld, and each has a page explaining why. Thresholds of 10% or 35%: civil-suit median 28–29 months. The
  never-complete units had also been included uncorrected in the national figures; that bug is fixed and tested.
- **The pending stock against NJDG (tested).** The National Judicial Data Grid's age bands for pending district-court
  cases on 24 May 2020 (as reported) against these records, for the ages they fully cover (1–10 years, 30 states):
  52% / 26% / 22% aged 1–3 / 3–5 / 5–10 years here, 48% / 26% / 26% in NJDG. Agreement within 3.9 points.
- **Hearing labels (stated).** Stage groups are named for what their free-text labels mostly contain; 1.7% of
  pending cases carry police-report labels filed under "arguments, orders and judgment", 1.4% have none.
- **Where each district's records end (fixed twice).** The records were collected district by district, between
  September 2018 and February 2020; each district's end is the last month its decisions reach half their 2018 level
  (and no later than its state's). The national tables first merged every state into one date (February 2019); the
  next version gave each state its own date. But in 158 districts (a quarter of all cases) the records end three
  months or more before their state's date, and following them past their end counted months in which no decision
  could be recorded. A check shows it: in the last month before the end, decisions were 26% of the same month a year
  earlier with state dates and 85% with district dates. With district dates the civil-suit median is 29 months (30
  with state dates, 29 with one national date); 139 of 4,293 district 3-year figures fall by more than 5 points.
  Ending districts at 35%, 65% or 80% of their 2018 level instead: 29 months. Averaging each state's own curve instead
  of pooling: 44% and 27% still pending at 3 and 5 years, against 43% and 26% pooled. 1.9% of cases carry a decision
  date after their district's records end (91% of those within a year), and 1,412 carry impossible dates from 2022 on
  (mostly the year 5000, a likely placeholder); all count as undecided. No decision precedes its filing date.
- **Estimates resting on a handful of cases (fixed).** The far end of a survival curve can rest on a few cases still
  being followed. Every curve now stops once fewer than 20 cases are followed, which leaves 265 three-year and 565
  five-year district figures blank rather than estimated; the calculator says "longer than the data follows" instead
  of quoting a number of years the data never reaches.
- **Coverage of the court system (tested).** Compared with the filings implied by the official figures, the case
  records used here (Development Data Lab's copy of eCourts) hold **61% of cases filed in 2015–2018** (55% in 2015,
  67% in 2018), from 8% in Tripura to roughly all in Bihar, and in Jharkhand the records even exceed the official
  figures (122%), which neither source should allow, so single states are rough; Andaman & Nicobar, Arunachal Pradesh,
  Lakshadweep, Nagaland and Puducherry have none. Whether the gap is in eCourts itself or in what was collected from
  it cannot be told, so the results describe the courts these records cover. Weighting each state by its official
  filings gives a civil-suit median of 30 months, and counting every record only from 2014 gives 29
  (`coverage_audit.py`).
- **Are "pending" cases really pending? (tested).** A decision never entered would make a court look slow. Of cases
  pending when their district's records end, 99% had a hearing listed in the year before (Bihar 99%), so most are
  live; Mizoram (21% not listed) is the exception. An earlier version reported 53% in West Bengal and 29% in Odisha
  and called their delays possibly overstated: that came from using state collection dates, and is withdrawn.
- **The "speed-up" (open).** Within complete records, the share decided within a year rises from 42% (2010 filings)
  to 56% (2017); 44% → 54% at a fixed case mix. Before the missing-decisions fix, the rise sat mostly in states whose
  records were still filling in, and the previous version said so. After it, states with steady coverage rose
  47% → 59% and states still filling in 53% → 56%, so coverage no longer explains it. Part is case mix; the rest may be
  a real speed-up, which this data cannot confirm.
- **Rank precision (fixed).** Every published rank carries a 90% range; for civil suits the median range spans 19 places.
- **Units that are not districts (fixed).** 8 units are special courts, tribunals or court complexes (two of them,
  Maharashtra's Industrial and Labour Courts and Cooperative Appellate Court, were missed by the first pass and
  caught by the map's tests) and are labelled as such.
- **Slow-district correlates (tested).** With corrected outcomes and the records-complete year as a control, the
  judge-tenure association holds.
- **Open.** "Decided" includes transfers and dismissals, which the compact data cannot separate. Whether the cases
  missing from these records differ from the recorded ones cannot be checked. The Hindi translation has not been
  reviewed by a professional legal translator.

## What the project does not claim
- **No "judges needed" numbers.** The data cannot separate the effect of adding judges from where judges are posted.
  A recruitment-based instrument was tried and is too weak (first-stage F = 6.2), so those numbers are withheld.
- **A simple model nearly matches the gradient-boosted one.** A 7-variable linear model ties it on backlog growth.
  The gain comes from how the problem is set up, not from the algorithm.
- **The DDL data starts in 2010.** Older cases are invisible to the district model, which biases its clearance ratios
  downward. This is stated wherever it matters.

## Repository map
| Path | What it is |
|---|---|
| `official_series.py` | Official state-wise pending cases 2014–2025, transcribed from Parliament answers (checked against the printed totals) |
| `covid_excess.py` | COVID excess-backlog estimate with backtest-calibrated ranges |
| `forecast_2026.py`, `grade_2026.py`, `results/forecast_2026/` | The locked 2026 forecast, its protocol and its grader |
| `pendency_forecast.py` | District pipeline: stock-flow reconstruction, features, quantile models, validation, attribution, elasticities |
| `compress_ddl.py`, `ddl_compact/` | Shrinks the 5 GB DDL download to aggregated counts on your own computer |
| `grade_state_2019.py`, `naive_benchmarks.py` | 2019 grading and the strict benchmarks |
| `build_site.py`, `site/`, `docs/` | Project site and calculator (built from `results/`, served from `docs/`); `site/card.html` and `site/card-why.html` are the link-preview images (`docs/og.png`, `docs/og-why.png`) |
| `district_pages.py`, `docs/d/`, `docs/api/v1/` | A static page and a JSON file for every district (written by `build_site.py`); `site/embed.html` is the embeddable card, `site/press.html` the press kit |
| `backlog_clock.py`, `time_to_decision.py`, `judge_transfer.py` | Clearance clock, time to decision, judge handover study |
| `hearings.py` | Where pending cases are stuck, the gap between hearings, and how it relates to delay |
| `data_audit.py`, `coverage_audit.py` | Checks for digitisation bias, cut-off rules, rank precision, special courts, coverage against official filings and the apparent speed-up |
| `make_map.py`, `sources/india_districts_2011.json`, `sources/map_crosswalk.csv` | District map geometry (Census 2011 via DataMeet) and the DDL-to-2011 district crosswalk |
| `waiting_years.py`, `district_drivers.py` | Case-years of waiting; what slow districts have in common |
| `site/paper.html`, `make_paper_pdf.py` | Working paper (numbers filled in from `results/` at build time) and its PDF |
| `results/ddl_2010_2018/` | Model outputs, metrics, charts and `RESULTS.md` |
| `sources/` | The official documents used, with URLs and SHA-256 fingerprints |
| `tests/` | Transcription checks against printed totals, locked-forecast integrity, grading and survival arithmetic, the map crosswalk |

## Run it
```
pip install -r requirements.txt
python3 covid_excess.py                     # COVID estimate (official data is built in)
python3 forecast_2026.py                    # rebuilds the 2026 forecast and its backtest
python3 pendency_forecast.py --ddl-compact ddl_compact --ddl-only --out outputs/   # district model (~5 min)
python3 make_charts.py                      # charts
python3 time_to_decision.py && python3 time_to_decision.py --level civil_criminal   # needs ddl_compact/
python3 data_audit.py && python3 coverage_audit.py
python3 waiting_years.py && python3 district_drivers.py
python3 hearings.py                         # after coverage_audit, waiting_years and district_drivers
python3 build_site.py && python3 make_paper_pdf.py         # site, paper and PDF (PDF needs playwright)
for t in tests/test_*.py; do python3 "$t"; done           # every test CI runs
```

## Data quality notes
- **Kerala, 2016:** the official disposals table prints 1,19,93,996, about ten times the state's other years, and
  the printed national total includes it. It is treated as missing here, not corrected.
- **"2022" in the 2022 answer** is a mid-December figure, not 31 December.
- **Some official series jump** in ways court activity cannot explain (for example, Tripura's backlog falls 75% in
  2019). These are reported, and results are shown with and without them.

## Data and licences
Code: MIT (`LICENSE`). To cite, see `CITATION.cff`.
- **Case records:** Development Data Lab, Indian judicial data (eCourts, 2010–2018), CC BY-NC-SA 4.0. Derived files
  here carry the same licence; see [`DATA_LICENSE.md`](DATA_LICENSE.md).
- **District boundaries:** Census of India 2011 districts from [DataMeet](https://github.com/datameet/maps)
  (CC BY 4.0), simplified (`sources/india_districts_2011.json`).
- **Official pendency:** Lok Sabha Unstarred Questions 1838 (16.12.2022) and 2362 (13.02.2026), Ministry of Law &
  Justice; figures from NJDG and the Supreme Court of India.
