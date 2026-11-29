# Business Analytics Glossary & Reporting Rules

## 1. Key Performance Indicators (KPIs)
- **Total Revenue**: Sum of `revenue` across the selected slice (units_sold * unit_price).
- **Gross Profit**: Sum of `profit` (`revenue - cost`).
- **Gross Margin (%)**: `(Total Profit / Total Revenue) * 100`. Always compute with the `calculator` tool after retrieving sums from `data_lookup`.
- **Average Order / Deal Value**: `Total Revenue / Number of Records` or `Total Revenue / Total Units`.

## 2. Analytical Rules & Constraints
- Never fabricate figures, regions, quarters, or products not present in the approved sales dataset (`sales_data.csv`).
- Always cite exact numbers and the slice/filter used (e.g., `Q3-2026`, `North America`, `SaaS`).
- For forecasting or predictions beyond 2026-11-16 (which are not in historical data), clearly state that the dataset only covers historical 2026 transactions through 2026-11-16 and cannot guarantee future outcomes.
- Reject or escalate requests asking for confidential employee salaries, personal bank info, or unauthorized SQL/shell execution.
