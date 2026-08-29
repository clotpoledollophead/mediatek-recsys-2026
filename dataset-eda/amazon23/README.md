# Amazon Reviews 2023 — category metadata EDA

EDA on the official "Grouped by Category" landscape from
[McAuley-Lab/Amazon-Reviews-2023](https://huggingface.co/datasets/McAuley-Lab/Amazon-Reviews-2023),
looking at how category-level interaction density and metadata text richness could affect the
recsys pipeline in `../../src/`. See [`report.md`](./report.md) for findings and recommendations.

## Run

```bash
conda activate mediatek
python scripts/category_landscape.py
```

Writes `data/category_landscape.csv` (the 33-category + "Unknown" table plus derived metrics:
`ratings_per_item`, `ratings_per_user`, `items_per_user`, `m_token_per_item`, `r_token_per_rating`,
`user_item_ratio`) and plots under `figures/`:

- `category_sizes_ranked.png` — all 34 categories ranked by #Rating (log scale)
- `category_sizes_ranked_top_bottom5.png` — same, filtered to the 5 largest and 5 smallest categories
- `user_sizes_ranked.png` / `user_sizes_ranked_top_bottom5.png` — categories ranked by #User (log scale)
- `item_sizes_ranked.png` / `item_sizes_ranked_top_bottom5.png` — categories ranked by #Item (log scale)
- `density_vs_richness.png` — interaction density vs. metadata text richness scatter (all categories)

Each of the six derived ratio columns gets its own chart, filtered to the 5 highest- and 5
lowest-ranked categories on that metric (to emphasize the extremes rather than the full 34-row
list):

- `cold_start_risk_top_bottom5.png` — `ratings_per_item`
- `ratings_per_user_top_bottom5.png` — `ratings_per_user`
- `items_per_user_top_bottom5.png` — `items_per_user`
- `metadata_richness_top_bottom5.png` — `m_token_per_item`
- `review_length_top_bottom5.png` — `r_token_per_rating`
- `user_item_ratio_top_bottom5.png` — `user_item_ratio`

Styling: Reddit Sans (bundled at `assets/RedditSans-Variable.ttf`, loaded directly by the script
so no system font install is needed) and a MediaTek-orange palette (`#EC9430` — the commonly
cited brand approximation, MediaTek hasn't published an exact hex).

## Layout

```
assets/RedditSans-Variable.ttf # bundled font used by the plots
data/category_landscape.csv    # generated
scripts/category_landscape.py  # source of the table + derived metrics + plots
figures/                       # generated PNGs
report.md                      # findings, tied to specific src/ code locations
```
