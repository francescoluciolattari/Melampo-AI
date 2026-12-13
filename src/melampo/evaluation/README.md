# Evaluation

This package contains the baseline evaluation and validation structure for Melampo.

Included components:

- validation matrix
- falsification program
- clinical validation plan

Since then (December 2026) it also holds the benches' own records: the review of Melampo's whole output by two
people (`output_review.py`, with its hidden checks against automation bias), the answers on a public reference's
errors (`reference_review.py`), the gold set and the review feedback. What each bench measured is in
`docs/en/VALIDATION.md`.

Future work should add calibration metrics, selective prediction metrics, OOD evaluation, and reader-study support.
