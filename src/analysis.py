import pandas as pd
import matplotlib.pyplot as plt

trades_df = pd.read_csv("../data/trader_data.csv")
sentiment_df = pd.read_csv("../data/fear_greed.csv")

trade_time_col = [c for c in trades_df.columns if "time" in c.lower()][0]
sentiment_date_col = [c for c in sentiment_df.columns if "date" in c.lower()][0]

trades_df[trade_time_col] = pd.to_datetime(
    trades_df[trade_time_col], format="mixed", dayfirst=True, errors="coerce"
)
sentiment_df[sentiment_date_col] = pd.to_datetime(
    sentiment_df[sentiment_date_col], format="mixed", dayfirst=True, errors="coerce"
)

trades_df = trades_df.dropna(subset=[trade_time_col])
sentiment_df = sentiment_df.dropna(subset=[sentiment_date_col])

trades_df["date"] = trades_df[trade_time_col].dt.date
sentiment_df["date"] = sentiment_df[sentiment_date_col].dt.date

sentiment_label_col = [
    c for c in sentiment_df.columns if c not in ["date", sentiment_date_col]
][0]

merged_df = trades_df.merge(
    sentiment_df[["date", sentiment_label_col]],
    on="date",
    how="left"
).rename(columns={sentiment_label_col: "Classification"})

merged_df = merged_df.dropna(subset=["Classification"])

pnl_col = [c for c in merged_df.columns if "pnl" in c.lower()][0]
price_col = [c for c in merged_df.columns if "price" in c.lower()][0]
size_col = [c for c in merged_df.columns if "size" in c.lower()][0]

leverage_cols = [c for c in merged_df.columns if "leverage" in c.lower()]
leverage_col = leverage_cols[0] if leverage_cols else None

trader_cols = [
    c for c in merged_df.columns
    if c.lower() in ["account", "user", "wallet", "address", "trader", "uid"]
]
trader_col = trader_cols[0] if trader_cols else None

merged_df["profitable"] = merged_df[pnl_col] > 0
merged_df["trade_amount"] = merged_df[price_col] * merged_df[size_col]

# ================= ANALYSIS =================

print(merged_df.groupby("Classification")[pnl_col].mean())
print(merged_df.groupby("Classification")["profitable"].mean())
print(merged_df.groupby("Classification")["trade_amount"].mean())

if leverage_col:
    print(merged_df.groupby("Classification")[leverage_col].mean())

# ================= VISUALIZATIONS =================

plt.figure()
merged_df.boxplot(column=pnl_col, by="Classification")
plt.suptitle("")
plt.title("PnL by Market Sentiment")
plt.show()

if leverage_col:
    plt.figure()
    merged_df.boxplot(column=leverage_col, by="Classification")
    plt.suptitle("")
    plt.title("Leverage by Market Sentiment")
    plt.show()

plt.figure()
merged_df.groupby("Classification")["profitable"].mean().plot(kind="bar")
plt.ylabel("Win Rate")
plt.title("Win Rate by Market Sentiment")
plt.show()

# ================= TOP TRADERS =================

if trader_col:
    top_traders = (
        merged_df.groupby(trader_col)[pnl_col]
        .sum()
        .sort_values(ascending=False)
        .head(10)
    )

    top_df = merged_df[merged_df[trader_col].isin(top_traders.index)]

    print(top_traders)

    if leverage_col:
        print(top_df.groupby("Classification")[leverage_col].mean())
