# DAX 40 vs S&P 500 — Valuation Deep Dive

> **"Which index is actually cheaper right now?"**

This project answers that question the rigorous way: not by comparing two P/E numbers,
but by decomposing the entire valuation gap into **sector-mix** (allocation) and
**company-level** (selection) effects using a symmetric Brinson attribution — computed
from live index constituents via `yfinance`.

---

## Key Findings (mid-2026 snapshot)

| Metric | DAX 40 | S&P 500 |
|---|---|---|
| Forward P/E | **13.0x** | 19.6x |
| Trailing P/E | 17.5x | 27.4x |
| Technology weight | 13.7% | 34.6% |
| Implied EPS growth | ~51% | ~48% |

- The DAX trades at a **~34% headline P/E discount** to the S&P 500.
- After Brinson decomposition, **virtually all of that discount is sector mix**, not
  genuinely cheaper companies.
- The DAX is overweight Industrials (31% vs 7%) and Financial Services (18% vs 11%),
  and underweight Technology (14% vs 35%).
- Within the same sectors, DAX and S&P companies trade at **similar multiples** —
  in Technology they are essentially identical (~21x each).
- **Cheaper ≠ better value.** You are buying a different economy, not hidden alpha.

---

## Methodology

- **Aggregation:** Cap-weighted, computed in earnings-yield (E/P) space.
  P/E does not aggregate linearly — averaging P/Es directly is a common mistake.
  `EY_index = Σ(w_i × EY_i)`, then `P/E = 1 / EY_index`.

- **Decomposition:** Symmetric Brinson attribution (exact, no residual):

```
W_D×EY_D − W_S×EY_S
  = (W_D − W_S) × (EY_D + EY_S)/2   ← allocation (sector mix)
  + (W_D + W_S)/2 × (EY_D − EY_S)   ← selection  (company level)
```

---

## Project Structure

```
dax-vs-sp500/
├── dax_vs_sp500_valuation.py   # main script (data + analysis + charts)
├── valuation_summary.csv       # index-level metrics output
├── sector_decomposition.csv    # per-sector Brinson attribution output
└── README.md
└── sp500 vs dax.png
```

---

## Usage

```bash
pip install yfinance pandas numpy matplotlib

# Live data (fetches ~540 tickers, takes ~5 min)
python dax_vs_sp500_valuation.py

# Offline mode — embedded mid-2026 illustrative snapshot, runs instantly
python dax_vs_sp500_valuation.py --offline
```

---

## Output

Running the script produces:
- **Console:** index-level valuation table + Brinson decomposition summary
- **Chart window:** 4-panel matplotlib figure (Headline Multiples, Sector Composition,
  Earnings-Yield Waterfall, Same-Sector P/E comparison)
- **CSVs:** `valuation_summary.csv`, `sector_decomposition.csv`

---

## Caveats

- `yfinance` data quality varies by ticker; names with missing/negative P/E are dropped.
- Dividend yield figures from `yfinance` can have unit inconsistencies (fraction vs percent).
- This is an educational project, not investment advice.

---

## Dependencies

```
yfinance>=0.2
pandas>=2.0
numpy>=1.24
matplotlib>=3.7
```

---

*Built by Ziya Utku Karadeniz — part of a weekly quant finance LinkedIn series.*
