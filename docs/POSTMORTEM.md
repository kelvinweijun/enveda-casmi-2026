# What the private leaderboard changed

## Outcome

The [Kaggle leaderboard](https://www.kaggle.com/competitions/enveda-CASMI26-molecule-id-mass-spectra/leaderboard) showed Varianceofx at **585 / 7,425** with **0.376** and a bronze indicator on 15 December 2026. Kaggle described the private results as preliminary. The public snapshot was 700 / 7,425 at 0.533. About 31% of the test set determined public scores and the other 69% determined private scores. Subtracting the two scores would conflate a change in test population with a change in model quality.

The [export](../results/submissions.csv) contains 122 records. At collection, 120 had both scores, one completed entry had blank scores and Protected Runner v2 was pending. Kaggle reported 121 entries in the leaderboard row. Empty scores are left missing. The API exported individual scores without the final selection flags. The submissions page showed automatic selection enabled before closing. The specific counted pair was not verified.

| Method | Submission | Public | Private |
| --- | ---: | ---: | ---: |
| Neural Tail | 59784238 | 0.524 | **0.378** |
| Majority First | 59833767 | 0.533 | 0.376 |
| First Isomer | 59833797 | 0.529 | 0.376 |
| Scaled Isomers | 59800049 | 0.531 | 0.375 |
| Scaled Iter17 | 59797232 | 0.529 | 0.375 |
| Isomer Consensus | 59786600 | 0.533 | 0.372 |
| Diverse Slot | 59837150 | 0.533 | 0.372 |
| Availability | 59858258 | 0.533 | 0.372 |
| Iter17 control | 59786122 | 0.532 | 0.370 |

Neural Tail beat the displayed team score by 0.002 on the private split. That difference was only visible after closing. The result cannot establish what rank or medal a different selection would have earned.

## Where the search went wrong

**Validation overrepresented familiar molecules.** The retrospective [catalogue audit](../results/silver_dec15_exposure_placebo_summary.csv) covered 1,091 rows with repeated identities. Every answer in the archive, development, independent and stress panels appeared in the training catalogue. For a rule that replaces a first guess absent from the catalogue with a listed candidate, those panels provided zero eligible correct leaders at risk. Even a blind preference could look strong. The mixed panel supplied the only 158 training-absent identities.

**The search repeatedly optimized similar lists.** In the [369-query replay](../results/silver_dec15_opportunity.csv), the answer rank stayed identical across all eight simulated rankers on 333 queries. The answer was missing from the stored inputs for 167 queries. Some historical inputs were truncated, so that count is specific to the replay. Across 158 external cases with full lists, 70 answers were missing. No reordering of those lists could recover them.

**The strongest validation result failed publicly.** First Isomer gained 0.01491 MRR over Isomer Consensus on the proxy panel with 11 wins and zero losses. All 11 involved identities represented in training. On Kaggle it lost 0.004 publicly and gained 0.004 privately. Of the five completed, locally positive variants in the [matched comparison](../results/silver_dec15_public_vs_proxy.csv), three scored lower publicly and two tied. Public feedback alone would have discarded useful private variants.

**The last queue left little room for feedback.** Protected Runner v1 was cancelled at about 23:03 Singapore time on 14 December after a prolonged queue. Its identical replacement cleared the preview and was submitted at 07:40:47 on 15 December, about 18 minutes before the 07:59 close. Availability had tied 0.533. All five last-day submissions were used. The later experimental combination of database voting and fingerprint-size correction was evaluated offline only. Its external gain of 0.00487 had an exploratory bootstrap interval from −0.00179 to +0.01230. Charging for displacement on older lists reduced the estimated gain to 0.00133.

## A more diagnostic experiment

For queries whose correct answer was one of the two leading same-formula structures, we compared FPNet preferences with preferences obtained from unrelated spectra. Donors shared the adduct set and were within 10% of the query precursor mass. Each query had at least eight donors. The candidate lists remained fixed, so this isolates one ranking signal and does not measure end-to-end retrieval.

| Subset | Correct FPNet choices | Unrelated-spectrum average | Existing ranking |
| --- | ---: | ---: | ---: |
| In training catalogue | 44 / 47 | 62.3% | 34 / 47 |
| Absent from training catalogue | 19 / 39 | 46.5% | 26 / 39 |

On the unseen subset, subtracting the donor background increased accuracy to 24 / 39. The [paired estimates](../results/mass_matched_forced_summary.csv) remain uncertain. Acquisition source and catalogue membership differ together. These results do not identify memorization as the cause. The unrelated-spectrum column is an FPNet control only.

## What to carry forward

1. Freeze a source-disjoint and scaffold-disjoint test before tuning. Include genuine out-of-catalogue correct leaders that a popularity rule can displace.
2. Track candidate recall separately from conditional ranking. Record the cost of displacing existing hits whenever new guesses enter a shortlist.
3. Evaluate a protected first guess with a learned tail against a first-guess challenger. Keep both branches eligible for final consideration when their errors differ, even when the public score favors one.
4. Reserve enough time for at least one full scoring cycle before the deadline. Queue duration is an operational risk and cannot explain the observed cross-split reversals by itself.
