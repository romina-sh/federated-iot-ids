# Two-person workflow

## Proposed responsibilities

- Data and evaluation lead — verify the label mapping and group split, review false positives, and report variation over multiple seeds.
- Federated learning lead — validate local updates, compare aggregation methods and measure how client imbalance affects performance.

## Review process

Agree on roles together. Each contributor works from their own GitHub account on a separate branch. Open a pull request describing the hypothesis, data split, tests and metric changes. Ask the other contributor to review before merging. Record credit for work actually completed.

Keep source datasets out of Git. Use separate validation data for future tuning. Report missed attacks alongside false positives.
