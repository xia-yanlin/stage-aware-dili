# Complete report content and later DILI concern upgrading

Date: 2026-09-05. This is a new post hoc extension of an existing, outcome-exposed analysis. It is not a new prospective, registered, or independently blinded validation.

The historical upgrading analyses remain authoritative for their original scope. This run asks whether adding the current report-content feature matrix changes their substantive conclusion.

- Population: the existing 430 source-cohort drugs initially classified as no or ambiguous concern, including 46 later upgrades to Less/Most concern and 384 stable drugs. No new inclusion criteria.
- Information: FAERS through 2015Q4 plus initial DILIrank category. DILIrank 1.0 was published in 2016; this is a retrospective reconstruction, not a system actually deployed in 2015.
- Target: the existing upward_revision variable. Current/future labels, drug identifiers, names, and metadata are not predictors.
- Baseline: the existing standardized logistic model with initial ambiguous status, log hepatic count, and log total count; C=0.3.
- Primary extension: all 196 frozen source-report features plus initial ambiguous status, using the existing temporal CatBoost settings: 350 trees, depth 3, learning rate 0.03, L2 leaf regularization 10. No tuning, early stopping, class weighting, or oversampling.
- Secondary extension: the same 197 inputs using standardized logistic regression, C=0.3. This comparison determines whether report content is useful without changing the learner; it cannot replace the primary candidate after results are seen.
- Evaluation: existing five repetitions of five-fold stratified cross-validation, seed 20260826 plus repeat, with drug-level mean out-of-fold predictions. Scaling is fitted within each training fold. Neither the 264-drug target cohort nor the 1076-drug refitted application model is used.
- Primary metric: paired AUPRC difference from the count baseline. Decision-facing outcome: later-upgrade hits at the already used Top-40 budget. Report AUROC, Brier score, log loss, and Top-10/20 as descriptive companion values.
- Uncertainty: 2000 paired outcome-stratified drug bootstrap resamples of fixed mean OOF predictions. These intervals do not cover model selection or training instability and are not independent confirmation.
- Interpretation: call a clear positive extension only if the primary AUPRC difference has a positive lower 95% bound and Top-40 hits exceed the baseline. Otherwise report the actual mixed, inconclusive, or adverse result without endpoint/threshold searching.
- Preserve all candidates, predictions, fold metrics, warnings, input hashes and run metadata. Do not overwrite historical assets or the manuscript. No further model searches in this run.

The architecture and this dataset have been examined in earlier project work. Reusing fixed historical settings controls the computational comparison; it does not make the extension outcome-naive.
