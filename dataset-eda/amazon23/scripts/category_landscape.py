"""EDA on the official Amazon Reviews 2023 "Grouped by Category" landscape.

Source table: https://huggingface.co/datasets/McAuley-Lab/Amazon-Reviews-2023
(README, "Grouped by Category" section), transcribed below.
"""
from __future__ import annotations

from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.font_manager as fm
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "data"
FIG_DIR = ROOT / "figures"
FONT_PATH = ROOT / "assets" / "RedditSans-Variable.ttf"

# MediaTek's brand orange is not published as an exact hex in their guidelines; #EC9430 is the
# commonly cited approximation (brandcolorcode.com). Paired here with a charcoal ink and a warm
# off-white background rather than pure black/white for a softer, on-brand look.
MTK_ORANGE = "#EC9430"
MTK_ORANGE_DARK = "#8A4B00"
MTK_INK = "#2B2622"
MTK_BG = "#FBF7F1"
MTK_GRID = "#E7DFD2"
MTK_CMAP = LinearSegmentedColormap.from_list("mediatek_orange", ["#FBF3E6", MTK_ORANGE, MTK_ORANGE_DARK])

# category, #User, #Item, #Rating, #R_Token, #M_Token
RAW_TABLE = [
    ("All_Beauty", "632.0K", "112.6K", "701.5K", "31.6M", "74.1M"),
    ("Amazon_Fashion", "2.0M", "825.9K", "2.5M", "94.9M", "510.5M"),
    ("Appliances", "1.8M", "94.3K", "2.1M", "92.8M", "95.3M"),
    ("Arts_Crafts_and_Sewing", "4.6M", "801.3K", "9.0M", "350.0M", "695.4M"),
    ("Automotive", "8.0M", "2.0M", "20.0M", "824.9M", "1.7B"),
    ("Baby_Products", "3.4M", "217.7K", "6.0M", "323.3M", "218.6M"),
    ("Beauty_and_Personal_Care", "11.3M", "1.0M", "23.9M", "1.1B", "913.7M"),
    ("Books", "10.3M", "4.4M", "29.5M", "2.9B", "3.7B"),
    ("CDs_and_Vinyl", "1.8M", "701.7K", "4.8M", "514.8M", "287.5M"),
    ("Cell_Phones_and_Accessories", "11.6M", "1.3M", "20.8M", "935.4M", "1.3B"),
    ("Clothing_Shoes_and_Jewelry", "22.6M", "7.2M", "66.0M", "2.6B", "5.9B"),
    ("Digital_Music", "101.0K", "70.5K", "130.4K", "11.4M", "22.3M"),
    ("Electronics", "18.3M", "1.6M", "43.9M", "2.7B", "1.7B"),
    ("Gift_Cards", "132.7K", "1.1K", "152.4K", "3.6M", "630.0K"),
    ("Grocery_and_Gourmet_Food", "7.0M", "603.2K", "14.3M", "579.5M", "462.8M"),
    ("Handmade_Products", "586.6K", "164.7K", "664.2K", "23.3M", "125.8M"),
    ("Health_and_Household", "12.5M", "797.4K", "25.6M", "1.2B", "787.2M"),
    ("Health_and_Personal_Care", "461.7K", "60.3K", "494.1K", "23.9M", "40.3M"),
    ("Home_and_Kitchen", "23.2M", "3.7M", "67.4M", "3.1B", "3.8B"),
    ("Industrial_and_Scientific", "3.4M", "427.5K", "5.2M", "235.2M", "363.1M"),
    ("Kindle_Store", "5.6M", "1.6M", "25.6M", "2.2B", "1.7B"),
    ("Magazine_Subscriptions", "60.1K", "3.4K", "71.5K", "3.8M", "1.3M"),
    ("Movies_and_TV", "6.5M", "747.8K", "17.3M", "1.0B", "415.5M"),
    ("Musical_Instruments", "1.8M", "213.6K", "3.0M", "182.2M", "200.1M"),
    ("Office_Products", "7.6M", "710.4K", "12.8M", "574.7M", "682.8M"),
    ("Patio_Lawn_and_Garden", "8.6M", "851.7K", "16.5M", "781.3M", "875.1M"),
    ("Pet_Supplies", "7.8M", "492.7K", "16.8M", "905.9M", "511.0M"),
    ("Software", "2.6M", "89.2K", "4.9M", "179.4M", "67.1M"),
    ("Sports_and_Outdoors", "10.3M", "1.6M", "19.6M", "986.2M", "1.3B"),
    ("Subscription_Boxes", "15.2K", "641", "16.2K", "1.0M", "447.0K"),
    ("Tools_and_Home_Improvement", "12.2M", "1.5M", "27.0M", "1.3B", "1.5B"),
    ("Toys_and_Games", "8.1M", "890.7K", "16.3M", "707.9M", "848.3M"),
    ("Video_Games", "2.8M", "137.2K", "4.6M", "347.9M", "137.3M"),
    ("Unknown", "23.1M", "13.2M", "63.8M", "3.3B", "232.8M"),
]

RATIO_COLS = [
    "ratings_per_item",
    "ratings_per_user",
    "items_per_user",
    "m_token_per_item",
    "r_token_per_rating",
    "user_item_ratio",
]

MULTIPLIERS = {"K": 1e3, "M": 1e6, "B": 1e9}


def apply_theme() -> None:
    if FONT_PATH.exists():
        fm.fontManager.addfont(str(FONT_PATH))
        family = fm.FontProperties(fname=str(FONT_PATH)).get_name()
    else:
        family = "sans-serif"
    plt.rcParams.update({
        "font.family": family,
        "figure.facecolor": MTK_BG,
        "axes.facecolor": MTK_BG,
        "savefig.facecolor": MTK_BG,
        "axes.edgecolor": MTK_INK,
        "axes.labelcolor": MTK_INK,
        "text.color": MTK_INK,
        "xtick.color": MTK_INK,
        "ytick.color": MTK_INK,
        "axes.titlesize": 14,
        "axes.titleweight": "bold",
        "axes.grid": True,
        "grid.color": MTK_GRID,
        "grid.linewidth": 0.8,
        "axes.spines.top": False,
        "axes.spines.right": False,
    })


def style_axes(ax) -> None:
    ax.set_axisbelow(True)
    ax.spines["left"].set_color(MTK_INK)
    ax.spines["bottom"].set_color(MTK_INK)


def parse_count(value: str) -> float:
    value = value.strip()
    suffix = value[-1]
    if suffix in MULTIPLIERS:
        return float(value[:-1]) * MULTIPLIERS[suffix]
    return float(value)


def build_dataframe() -> pd.DataFrame:
    rows = [
        {
            "category": category,
            "num_users": parse_count(users),
            "num_items": parse_count(items),
            "num_ratings": parse_count(ratings),
            "num_review_tokens": parse_count(r_tokens),
            "num_metadata_tokens": parse_count(m_tokens),
        }
        for category, users, items, ratings, r_tokens, m_tokens in RAW_TABLE
    ]
    df = pd.DataFrame(rows)
    df["ratings_per_item"] = df["num_ratings"] / df["num_items"]
    df["ratings_per_user"] = df["num_ratings"] / df["num_users"]
    df["items_per_user"] = df["num_items"] / df["num_users"]
    df["m_token_per_item"] = df["num_metadata_tokens"] / df["num_items"]
    df["r_token_per_rating"] = df["num_review_tokens"] / df["num_ratings"]
    df["user_item_ratio"] = df["num_users"] / df["num_items"]
    return df.sort_values("num_ratings", ascending=False).reset_index(drop=True)


def plot_ranked_bar(
    df: pd.DataFrame,
    value_col: str,
    xlabel: str,
    title: str,
    filename: str,
    log_scale: bool = False,
    top_bottom: int | None = None,
) -> None:
    ordered = df.sort_values(value_col)
    if top_bottom is not None:
        ordered = pd.concat([ordered.head(top_bottom), ordered.tail(top_bottom)])
        title = f"{title}\n(top {top_bottom} and bottom {top_bottom})"
    n = len(ordered)
    colors = MTK_CMAP(pd.Series(range(n)) / max(n - 1, 1))
    fig, ax = plt.subplots(figsize=(10, max(3, n * 0.45)))
    ax.barh(ordered["category"], ordered[value_col], color=colors, edgecolor=MTK_ORANGE_DARK, linewidth=0.4)
    if log_scale:
        ax.set_xscale("log")
    ax.set_xlabel(xlabel)
    ax.set_title(title)
    style_axes(ax)
    fig.tight_layout()
    fig.savefig(FIG_DIR / filename, dpi=150)
    plt.close(fig)


def plot_density_vs_richness(df: pd.DataFrame) -> None:
    fig, ax = plt.subplots(figsize=(10, 8))
    ax.scatter(
        df["m_token_per_item"], df["ratings_per_item"],
        s=70, color=MTK_ORANGE, edgecolor=MTK_INK, linewidth=0.6, zorder=3,
    )
    for _, row in df.iterrows():
        ax.annotate(
            row["category"],
            (row["m_token_per_item"], row["ratings_per_item"]),
            fontsize=7,
            color=MTK_INK,
            xytext=(3, 3),
            textcoords="offset points",
        )
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlabel("Metadata tokens per item (text richness, log scale)")
    ax.set_ylabel("Ratings per item (interaction density, log scale)")
    ax.set_title("Interaction density vs. metadata text richness by category")
    style_axes(ax)
    fig.tight_layout()
    fig.savefig(FIG_DIR / "density_vs_richness.png", dpi=150)
    plt.close(fig)


RATIO_CHART_SPECS = [
    dict(
        value_col="ratings_per_item",
        xlabel="Ratings per item (lower = sparser = higher cold-start risk)",
        title="Cold-start-risk proxy by category",
        filename="cold_start_risk_top_bottom5.png",
    ),
    dict(
        value_col="m_token_per_item",
        xlabel="Metadata tokens per item (text richness for Mamba encoding)",
        title="Metadata text richness by category",
        filename="metadata_richness_top_bottom5.png",
    ),
    dict(
        value_col="r_token_per_rating",
        xlabel="Review tokens per rating (average review length)",
        title="Review length by category",
        filename="review_length_top_bottom5.png",
    ),
    dict(
        value_col="user_item_ratio",
        xlabel="Users per item (higher = fewer items relative to users = more market concentration)",
        title="User:item ratio by category",
        filename="user_item_ratio_top_bottom5.png",
    ),
]


def main() -> None:
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    apply_theme()
    df = build_dataframe()
    df.to_csv(DATA_DIR / "category_landscape.csv", index=False)

    plot_density_vs_richness(df)

    size_charts = [
        dict(
            value_col="num_ratings",
            xlabel="#Rating (log scale)",
            title="Amazon Reviews 2023: category size ranked by #Rating",
            filename="category_sizes_ranked.png",
            log_scale=True,
        ),
        dict(
            value_col="num_users",
            xlabel="#User (log scale)",
            title="Amazon Reviews 2023: category size ranked by #User",
            filename="user_sizes_ranked.png",
            log_scale=True,
        ),
        dict(
            value_col="num_items",
            xlabel="#Item (log scale)",
            title="Amazon Reviews 2023: category size ranked by #Item",
            filename="item_sizes_ranked.png",
            log_scale=True,
        ),
        # added: full-range ranked chart for items-per-user, in addition to the
        # top/bottom-5 view (moved here from RATIO_CHART_SPECS so it also gets
        # the full-ranking chart like the other size metrics do).
        dict(
            value_col="items_per_user",
            xlabel="Items per user (avg. items bought per user)",
            title="Amazon Reviews 2023: items bought per user by category",
            filename="items_per_user.png",
        ),
        # added: full-range ranked chart for ratings-per-user (avg. purchase/
        # interaction history length per user), also moved here from
        # RATIO_CHART_SPECS for the same reason as items_per_user above.
        dict(
            value_col="ratings_per_user",
            xlabel="Ratings per user (avg. purchase history length per user)",
            title="Amazon Reviews 2023: avg. purchase history length per user by category",
            filename="ratings_per_user.png",
        ),
    ]
    for chart in size_charts:
        plot_ranked_bar(df, **chart)
        top_bottom_filename = chart["filename"].replace(".png", "_top_bottom5.png")
        plot_ranked_bar(df, **{**chart, "filename": top_bottom_filename}, top_bottom=5)

    for chart in RATIO_CHART_SPECS:
        plot_ranked_bar(df, **chart, top_bottom=5)

    print(df.to_string(index=False))
    print()
    print(df.set_index("category")[RATIO_COLS].to_string())


if __name__ == "__main__":
    main()
