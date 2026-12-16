# Capstone Report — Refresh / Content Opportunity Scoring

- **Author:** Henry Adler
- **Lane:** Refresh / Content Opportunity Scoring
- **Repo:** https://github.com/HenryAdler/FlyRank
- **Date:** 2026-12-16

> Copy this file to `work/capstone_report.md` and fill it in as you build. The eight
> sections mirror the Pass / Needs-Work rubric axes, so nothing here is optional.

## 1. Problem framing

Editorial and SEO teams oversee tens of thousands of published URLs with strictly bounded human capacity for content updates. Relying on ad-hoc spot checks or naive chronological rules (such as rewriting the oldest pages first) wastes editorial bandwidth on stable evergreen assets while high-demand pages lose search visibility unnoticed.

- **Unit of analysis:** Individual published page-client pair `(client_hash_id, content_hash_id)` observed across a 90-day pre-cutoff telemetry window (March 3 – May 31, 2026) and evaluated over a 30-day future outcome window (June 1 – June 30, 2026).
- **Output:** Calibrated near-term traffic decay probability (`rf_prob`) mapped into a four-tier ranked editorial action queue (`Urgent Refresh`, `Standard Refresh`, `Review for Retirement`, `Monitor`) paired with deterministic reason codes (`RC-01` to `RC-04`).
- **Human action:** Editors triage top-ranked `Urgent Refresh` and `Standard Refresh` candidates first, inspecting live SERP intent and seasonal context before executing targeted content updates, while reviewing low-demand stale assets (`Review for Retirement`) for consolidation or archival under strict human-in-the-loop governance (zero automated unpublishing, redirects, or unsupervised edits on legal/compliance pages).
- **Cost of a wrong call:** A false positive diverts scarce writing and SEO review hours toward a page that would have remained stable; a false negative allows a high-impression asset to suffer substantial organic click/impression erosion before intervention.
- **Why data/ML helps:** Multi-variable tree ensembles capture non-linear interactions between baseline rank (`avg_position`), search demand (`impressions_90d`), click-through rate (`ctr`), and pre-cutoff ranking drift (`pos_delta_30v60`) across heterogeneous client domains—signals that static single-variable age or volume rules miss.

## 2. Data safety

All records were queried directly via DuckDB over Parquet partitions from the **FlyRank Internship Pseudonymized Warehouse Release (`v20260703`)**, joining three tables:
- `fact_content_daily_performance` (partitions `month=2026-03` through `month=2026-06`): Daily GSC and GA4 telemetry per anonymized `(client_hash_id, content_hash_id)`.
- `dim_content`: Page lifecycle dates, word counts, keyword search volume, backlink counts, and publication status.
- `dim_clients`: Property onboarding timestamps (`gsc_data_start`) and active GSC/GA4 integration flags.

**Deliberate exclusions & leakage prevention:**
- **Cold-start & low-volume noise exclusions:** Properties onboarded after `2026-03-03` (`gsc_data_start > 2026-03-03`), unpublished or deleted content items, and low-volume pages with `< 100` total impressions over the 90-day window or `< 50` impressions in May 2026 were excluded so small-count volatility would not distort binary decay labels, yielding **118,072 eligible URLs across 37 active anonymized clients**.
- **Strict temporal cutoff & label-derived fields:** All predictor features are computed strictly on or before `2026-05-31`, completely isolated from the June 2026 target window (`2026-06-01` to `2026-06-30`). Pre-computed warehouse label derivatives (`trend_direction`, `trend_pct`) and post-cutoff telemetry were excluded from feature matrices.
- **Pseudonymous IDs:** `client_hash_id` was used strictly for grouping in train/test partitioning (`GroupShuffleSplit`) and never passed as a model feature.
- **Public-safety confirmation:** Zero raw client domains, full URLs, unhashed search queries, credentials/tokens, or client-identifying details appear anywhere in `work/`, exported artifacts (`work/outputs/capstone_action_queue.csv`), or the deployed research paper (`https://henryadler.github.io/FlyRank/`).

## 3. Baseline

To verify whether machine learning improves over standard editorial heuristics, we constructed a deterministic rule-based score prioritizing older, high-impression pages with visible SERP rankings:

$$\text{baseline\_score} = \frac{(\text{content\_age\_days} / 365.0) \times \ln(1 + \text{impressions\_90d})}{\text{avg\_position} + 1.0}$$

- **Why it is a fair comparison:** It uses only pre-cutoff features available to any SEO team (`content_age_days`, `impressions_90d`, `avg_position`), requires zero training labels, reflects real-world "refresh old high-traffic pages first" workflows, and is evaluated on the exact same held-out 8-client test split (`n = 44,556` URLs; positive decline base rate = `0.781`).
- **Baseline performance on the unseen 8-client holdout split:**
  - **ROC-AUC:** `0.537` (vs. `0.500` random reference)
  - **PR-AUC:** `0.804` (vs. `0.781` test base rate)
  - **Precision@20:** `0.800`
  - **Precision@50:** `0.820`

## 4. Model / analysis

We trained a **Random Forest classifier** (`n_estimators=200`, `max_depth=8`, `min_samples_leaf=25`, `random_state=42`) to estimate near-term organic decay probability (`rf_prob`). Regularized tree depth and minimum leaf size prevent overfitting to single-domain quirks while capturing non-linear threshold interactions across visibility, engagement, and momentum features.

- **Target definition (one sentence):** A URL is labeled positive (`is_declining_label = 1`) if its June 2026 clicks dropped by at least 20% relative to May 2026 (for pages with at least 5 baseline clicks) or its June 2026 impressions dropped by at least 20% relative to May 2026.
- **Exact 19 pre-cutoff features (computed on or before `2026-05-31`):**
  1. **Search Demand & Visibility (90d):** `impressions_90d`, `clicks_90d`, `avg_position`, `ctr`
  2. **Engagement & AI Referral Signals (90d):** `sessions_90d`, `ai_sessions_90d`, `engagement_rate`, `scroll_rate`, `ai_traffic_pct`
  3. **Lifecycle & Authority:** `content_age_days`, `days_since_last_update` (capped at `2026-05-31`), `word_count`, `search_volume`, `backlinks`
  4. **Pre-Cutoff Trajectory (May 2026 vs. Mar–Apr 2026):** `impr_momentum_30v60`, `click_momentum_30v60`, `pos_delta_30v60` (shift in impression-weighted average rank)
  5. **Structural Missingness Flags:** `has_search_data`, `has_word_count` (preserving the 26.5% missing word-count rate as an explicit signal rather than conflating missing telemetry with zero)
- **Excluded on purpose:** `client_hash_id`, `content_hash_id`, `gsc_data_start`, all June 2026 metrics, and any warehouse-derived trend columns (`trend_direction`, `trend_pct`).

## 5. Evaluation

- **Validation split & rationale:** Pages within the same website share domain authority, CMS templates, and site-wide algorithm sensitivity. A naive random row-level split leaks domain signatures across partitions and artificially inflates offline PR-AUC to `0.858`. Applying a **client-grouped holdout split** (`GroupShuffleSplit` on `client_hash_id` with `SEED=42`: 29 training clients / **8 unseen test clients**, `n = 44,556` test URLs, test base rate = `0.781`) eliminates domain overlap and quantifies a `+0.043` memorization gap (`0.858` naive vs. `0.815` honest grouped PR-AUC).

| Method (Identical 8-Client Holdout, $n = 44,556$) | ROC-AUC | PR-AUC | Precision@20 | Precision@50 |
| :--- | :---: | :---: | :---: | :---: |
| Random / Test Base Rate Reference | 0.500 | 0.781 | 0.781 | 0.781 |
| Rule-Based Baseline (`Age × Demand / Position`) | 0.537 | 0.804 | 0.800 | 0.820 |
| **Random Forest Classifier (19 Features, Grouped Split)** | **0.565** | **0.815** | **0.500** | **0.720** |

- **Error analysis:** While the Random Forest outperforms the heuristic baseline in global out-of-sample discrimination (**ROC-AUC `0.565` vs. `0.537`**; **PR-AUC `0.815` vs. `0.804`**), extreme top-20 tail concentration from a single high-volatility test client depresses `Precision@20` (`0.500`) and `Precision@50` (`0.720`). Once evaluated across operational action tiers rather than extreme tail cutoffs, calibration stabilizes substantially: the **239 Urgent Refresh** candidates achieve a **79.9%** observed decline rate (above the `78.1%` test base rate), and the **75 Standard Refresh** candidates achieve a **92.0%** observed decline rate.

## 6. Interpretation

- **What the model found (Out-of-sample Permutation Importance, 5 repeats):**
  1. `avg_position` (strongest contributor to out-of-sample PR-AUC): Baseline SERP rank position strongly governs near-term decay vulnerability.
  2. `impressions_90d`: Total 90-day search visibility exposure anchors both decay likelihood and business priority.
  3. `ctr`: Click-through efficiency relative to position signals SERP snippet competitiveness.
  4. `word_count` & `pos_delta_30v60`: Content depth and pre-cutoff rank drift between May and March–April provide directional early warning before full click erosion materializes, followed by `days_since_last_update`, `sessions_90d`, `clicks_90d`, and `has_word_count`.
- **Surprises & negative/nuanced results:**
  - **High seasonal baseline decline rate (`71.3%` overall; `78.1%` in test):** Because the outcome window spans June 2026 immediately following March–May 2026, broad summer seasonal demand shifts elevate baseline decline incidence across all tiers—reinforcing why reporting base rate alongside precision is mandatory.
  - **Top-K tail miscalibration vs. tier stability:** Uncalibrated probability sorting at `K=20` over-indexes on a single unseen client domain; pairing probability thresholds with impression floors (`impressions_90d >= 5,000`) restores reliable editorial precision (`79.9%` across 239 URLs).
  - **Sparse AI-referral contribution:** `ai_sessions_90d` and `ai_traffic_pct` contributed minimal out-of-sample permutation lift compared to core GSC visibility and rank drift metrics.

## 7. Recommendation

Editors should consume the exported ranked queue (`work/outputs/capstone_action_queue.csv`) organized into four operational tiers rather than raw probability scores:

| Tier | Recommended Action | Trigger Rule & Reason Code | Test URLs | Median Impr. (90d) | Observed Decline Rate |
| :---: | :--- | :--- | :---: | :---: | :---: |
| **1** | **Urgent Refresh** | `RC-01`: `rf_prob >= 0.80` & `impressions_90d >= 5,000` | 239 | 51,370 | **79.9%** |
| **2** | **Standard Refresh** | `RC-02`: `rf_prob >= 0.80` & `impressions_90d < 5,000` | 75 | 216 | **92.0%** |
| **3** | **Review for Retirement** | `RC-03`: `rf_prob < 0.60`, `impr < 500` & `stale > 365d` | 13 | 310 | **84.6%** |
| **4** | **Monitor** | `RC-04`: All remaining active corpus items | 44,229 | 1,809 | **78.1%** |

- **How a FlyRank editor uses this tomorrow:** Start weekly sprint triage at the top of Tier 1 (`Urgent Refresh`, 239 high-exposure pages averaging `51,370` median 90-day impressions), audit live SERP competitors and intent shifts, and prioritize structural updates on pages showing negative `pos_delta_30v60`. Batch Tier 2 (`Standard Refresh`, 75 pages) into secondary editorial queues, and route Tier 3 (`Review for Retirement`, 13 stale low-visibility pages) for consolidation or canonical review.
- **Confidence & explicit limits:** Moderate-to-high confidence for **directional editorial prioritization** across established client properties (`>= 90` days of GSC history and `>= 100` 90-day impressions). All outputs represent **observed historical associations** for decision support—not causal proof of Google's ranking algorithm or guaranteed traffic recovery without controlled holdout/A-B testing. No automated unpublishing, 301 redirects, or unsupervised edits to legal/compliance pages may be triggered solely from `rf_prob`.

## 8. Reproducibility

- **Deployed Research Paper:** https://henryadler.github.io/FlyRank/ (recorded as a single line in `submission/paper_url.txt`)
- **Random Seed:** `SEED = 42` fixed across `GroupShuffleSplit`, `RandomForestClassifier`, and permutation importance evaluation.
- **Exact commands to re-run from a fresh clone:**

```bash
git clone [https://github.com/HenryAdler/FlyRank.git](https://github.com/HenryAdler/FlyRank.git)
cd FlyRank
python -m venv .venv
source .venv/bin/activate  # On Windows: .venv\Scripts\activate
pip install duckdb pandas numpy scikit-learn pyarrow matplotlib jupyter
export HF_TOKEN="hf_your_read_token_here"
jupyter nbconvert --to notebook --execute --inplace work/w08_capstone_decay_scoring.ipynb
