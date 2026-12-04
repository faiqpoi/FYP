# Synthetic construction projects dataset

30,000 rows, same 12 columns as `construction_projects_github.csv`.

- ~22k rows follow the statistical relationships fitted on the original data.
- ~8k rows are coverage rows: every `delay_days` 0-90, `safety_incidents` 0-15,
  `material_delay_days` 0-60, `weather_delay_days` 0-45, and wide budget (0.5M-300M),
  duration, workers, equipment and completion ranges.
- `budget_variance = actual_cost - project_budget`; `delay_risk` is Low (0-7), Medium (8-20), High (21+) days.
- High risk is deliberately oversampled (~15% vs ~8% in the original).
- Because of the coverage rows, overall correlations are stronger than in the real data.

Regenerate: `python synthetic_data/generate_synthetic.py`
