# Amazon Reviews 2023 — category landscape EDA

Source: the official "Grouped by Category" table published in the
[McAuley-Lab/Amazon-Reviews-2023](https://huggingface.co/datasets/McAuley-Lab/Amazon-Reviews-2023)
README (all 33 categories + "Unknown"). Regenerate the numbers/plots referenced below with
`scripts/category_landscape.py` (writes `data/category_landscape.csv` and PNGs under `figures/`).

## What this means for the recsys pipeline

Two places in the codebase currently treat "category" as a single flat signal, uniformly across
whichever Amazon subset is passed to `run_mamba_rl.sh`/`run.sh`:

- `src/data.py::_metadata_text` (line 39-44) builds Mamba input text from `title`, `subtitle`,
  and `main_category` only.
- `src/train_mamba_rl.py`'s `CatalogPriors.popularity` (~line 131-146) derives popularity purely
  from observed interaction counts, with no category term.

The landscape numbers show that treating every category the same is a bigger assumption than it
looks, on two axes that matter to that code:

**1. Interaction density (`ratings_per_item`) varies ~75x across categories.**
`Digital_Music` (1.85 ratings/item) and `Amazon_Fashion` (3.03) sit at the sparse end —
close to what a cold-start item looks like on average, even before any train/test split. At the
dense end, `Gift_Cards` (138.6) and `Software` (54.9) have deep per-item signal, but both are
small, non-representative catalogs (1.1K and 89.2K items respectively) skewed by a few
extremely popular ASINs, which is exactly the kind of category `CatalogPriors.popularity` would
over-index on if trained across categories without normalization. `All_Beauty`, `Appliances`,
and `Arts_Crafts_and_Sewing` — the three subsets already exercised by this repo — sit at 6.2,
22.3, and 11.2 respectively, i.e. Appliances is ~3.6x denser than All_Beauty. Runs compared
across these three categories are implicitly comparing different sparsity regimes, not just
different content domains.

**2. Metadata text richness (`m_token_per_item`) is not just lower for sparse categories —
it can collapse entirely.** Most categories cluster in the 550-1060 metadata-tokens-per-item
range (Electronics and Kindle_Store top out at ~1063), so `_metadata_text` generally has
comparable material to work with. The outlier is **`Unknown`** at **17.6 tokens/item** — two
orders of magnitude below every named category — despite being the single largest bucket by item
count (13.2M items, more than any named category). If `Unknown`-tagged items ever entered
training (e.g. via a subset that doesn't filter `main_category`), `_metadata_text` would emit
near-empty strings for a large fraction of the catalog, starving the Mamba encoder of signal
exactly where the model has the least other information to fall back on.

**3. Market concentration (`user_item_ratio`) flags where per-item popularity is noisiest.**
`Gift_Cards` (120.6 users per item) and `Software` (29.2) have so few items relative to users
that per-item interaction counts are dominated by a handful of catalog entries — popularity
scores computed there are high-variance and not a good prior to transfer to denser categories.
`Digital_Music`, `Books`, and `Clothing_Shoes_and_Jewelry` sit at the other extreme
(1.4-3.1 users/item), closer to a real long-tail catalog.

## Recommendation

- If `main_category`/category-scoped training ever mixes categories in one run, popularity
  priors (`--popularity-alpha`) should be normalized within-category before blending, not
  computed on raw pooled interaction counts — categories 10-100x denser than others (Gift_Cards,
  Software) would otherwise dominate the popularity signal.
- Any pipeline change that could admit `main_category == "Unknown"` items should filter them out,
  or special-case them, given `_metadata_text` would have almost nothing to encode for that slice.
- Among the three categories this repo already runs (`All_Beauty`, `Appliances`,
  `Arts_Crafts_and_Sewing`), results are not directly comparable on Recall/NDCG without accounting
  for the ~3.6x density gap between All_Beauty and Appliances — Appliances' better numbers (if
  observed) may reflect density, not category-specific model behavior.
