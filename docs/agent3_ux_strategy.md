# Strata | Product strategy

Design hypotheses from the local API, pipeline and tests. No interviews have been conducted.

## People and decisions
* A portfolio lead brings a file of booked loans and mature outcomes. She wants a defensible shortlist for management and needs to know what could go wrong on newer customers.
* A policy analyst brings a saved model and incoming applications. He needs to estimate review workload under two cutoffs and explain a change to one applicant's estimate.
* A validator needs to reproduce assumptions, inspect exclusions and separate ranking from probability error. A sponsor needs the conclusion and its limits first.

## Choosing a structure
A dashboard assumes ongoing monitoring and reliable history that this server lacks. A single wizard helps beginners but makes repeat scoring tedious. Choose a task workspace with guided construction and direct access to downstream tools. Keep the same left rail and selected model across those tools. Home prioritizes a new assessment, a synthetic rehearsal and existing work. Resume the last setup in this tab after checking the dataset still exists. Keep applicant details in memory only.

## Journeys
1. Define the adverse event and time window. Import a CSV or practice. Suggest roles by name and require confirmation of coding. Stop for invalid outcomes. Flag gaps, suspected sensitive fields and redundancy. Let the owner verify timing, remove columns and inspect examples. Preview precedes automatic training filters.
2. Start with a scaled linear baseline. Offer nonlinear comparison and disclose validation, filtering and search assumptions on demand. Use real request state. Compare validation ranking, then read held-out error, generalization gaps and drivers. Print the evidence. Save a distinct candidate for independent review. Registration carries no approval.
3. Pick a saved model and later cohort. Check compatibility before computing shifts. Compare estimates with observed outcomes only when available. Locate changes by period and segment before investigating collection or policy changes.
4. Hold one case fixed and change one field, or rescore a cohort under another policy. Compare against the initial result. Estimates are associations and thresholds are human choices.

## Interaction and visual system
Use a quiet blue-grey canvas, ink navigation, cobalt actions and fine ruled tables. A folded strata mark and layered contour lines identify the workspace. Each view starts with the decision, followed by evidence, action and optional technical detail. Reserve amber for review and red for blockers. Use explicit labels, focus rings, compact mobile navigation and scrollable tables. Anchor bars at zero, label units and values, show exact observations on hover or focus and keep comparable axes fixed. Pair graphics with text. Keep errors near the task and preserve inputs for retry.

Test whether a first-time lead can identify leakage, explain ranking versus actual rates, locate an unsaved run and describe what a cutoff changes. Watch for users mistaking synthetic data for recent business, or a saved model for authorization.
