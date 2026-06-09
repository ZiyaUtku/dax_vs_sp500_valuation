
"""
DAX 40 vs S&P 500 — valuation comparison & sector decomposition
================================================================
Question: "Which index is actually cheaper right now?"

Run:
    pip install yfinance pandas numpy matplotlib
    python dax_vs_sp500_valuation.py           # live data
    python dax_vs_sp500_valuation.py --offline  # embedded snapshot
"""

from __future__ import annotations
import argparse, sys
import numpy as np
import pandas as pd

# ---------------------------------------------------------------------------
# 0. CONSTITUENTS
# ---------------------------------------------------------------------------
DAX_TICKERS = [
    "SAP.DE","SIE.DE","ALV.DE","DTE.DE","AIR.DE","MUV2.DE","MBG.DE",
    "BMW.DE","VOW3.DE","BAS.DE","BAYN.DE","DBK.DE","IFX.DE","ADS.DE",
    "RWE.DE","DB1.DE","EOAN.DE","DHL.DE","HEN3.DE","MRK.DE","VNA.DE",
    "RHM.DE","SHL.DE","ENR.DE","CBK.DE","FRE.DE","HEI.DE","BEI.DE",
    "SY1.DE","P911.DE","QIA.DE","ZAL.DE","CON.DE","DTG.DE","MTX.DE",
    "PAH3.DE","SRT3.DE","1COV.DE","FME.DE","HNR1.DE",
]

_UA = ("Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 "
       "(KHTML, like Gecko) Chrome/123.0 Safari/537.36")

def _get_html(url, timeout=30):
    import urllib.request, io
    req = urllib.request.Request(url, headers={"User-Agent": _UA})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return r.read().decode("utf-8","replace")

def fetch_sp500_tickers():
    import io
    tables = pd.read_html(io.StringIO(_get_html(
        "https://en.wikipedia.org/wiki/List_of_S%26P_500_companies")))
    return tables[0]["Symbol"].astype(str).str.replace(".","-",regex=False).tolist()

# ---------------------------------------------------------------------------
# 1. DATA LAYER
# ---------------------------------------------------------------------------
def _normalise_yield(raw):
    if raw is None: return np.nan
    return float(raw) if raw > 1 else float(raw) * 100.0

def fetch_fundamentals(tickers):
    import yfinance as yf
    rows = {}
    for i, t in enumerate(tickers, 1):
        try:
            info = yf.Ticker(t).info
            rows[t] = {
                "sector":        info.get("sector"),
                "market_cap":    info.get("marketCap"),
                "forward_pe":    info.get("forwardPE"),
                "trailing_pe":   info.get("trailingPE"),
                "dividend_yield":_normalise_yield(info.get("dividendYield")),
                "forward_eps":   info.get("forwardEps"),
                "trailing_eps":  info.get("trailingEps"),
            }
        except Exception as e:
            print(f"  ! {t}: {e}", file=sys.stderr)
        if i % 25 == 0:
            print(f"  ...{i}/{len(tickers)} fetched", file=sys.stderr)
    return _clean(pd.DataFrame.from_dict(rows, orient="index"))

def _clean(df):
    before = len(df)
    df = df.copy()
    for c in ["market_cap","forward_pe","trailing_pe",
              "dividend_yield","forward_eps","trailing_eps"]:
        df[c] = pd.to_numeric(df[c], errors="coerce")
    df = df[(df["market_cap"] > 0) & (df["forward_pe"] > 0)]
    df["sector"] = df["sector"].fillna("Unknown")
    dropped = before - len(df)
    if dropped:
        print(f"  dropped {dropped} names with missing/invalid data", file=sys.stderr)
    return df

# ---------------------------------------------------------------------------
# 2. AGGREGATION
# ---------------------------------------------------------------------------
def index_metrics(df):
    mcap = df["market_cap"]
    w    = mcap / mcap.sum()
    fwd_earn = mcap / df["forward_pe"]
    fwd_pe   = mcap.sum() / fwd_earn.sum()
    m = df["trailing_pe"] > 0
    trail_pe = mcap[m].sum() / (mcap[m] / df["trailing_pe"][m]).sum()
    dy = float((w * df["dividend_yield"]).sum(skipna=True))
    g  = df["forward_eps"] / df["trailing_eps"] - 1.0
    gm = (df["trailing_eps"] > 0) & np.isfinite(g) & (g.between(-0.9, 3.0))
    growth = float((w[gm] / w[gm].sum() * g[gm]).sum()) if gm.any() else np.nan
    sec_w  = df.groupby("sector").apply(lambda x: x["market_cap"].sum()) / mcap.sum()
    tech_w = float(sec_w.get("Technology", 0.0))
    return {
        "forward_pe":     fwd_pe,
        "trailing_pe":    trail_pe,
        "earnings_yield": 1.0 / fwd_pe,
        "dividend_yield": dy,
        "eps_growth":     growth,
        "tech_weight":    tech_w,
        "sector_weights": sec_w.sort_values(ascending=False),
        "n": len(df),
    }

def sector_table(df):
    g      = df.groupby("sector")
    mcap_s = g["market_cap"].sum()
    earn_s = g.apply(lambda x: (x["market_cap"] / x["forward_pe"]).sum())
    return pd.DataFrame({
        "weight":        mcap_s / mcap_s.sum(),
        "earnings_yield": earn_s / mcap_s,
    })

# ---------------------------------------------------------------------------
# 3. DECOMPOSITION (symmetric Brinson)
# ---------------------------------------------------------------------------
def decompose(dax_sec, sp_sec):
    sectors = sorted(set(dax_sec.index) | set(sp_sec.index))
    recs = []
    for s in sectors:
        wD = dax_sec["weight"].get(s, 0.0)
        wS = sp_sec["weight"].get(s, 0.0)
        eD = dax_sec["earnings_yield"].get(s, np.nan)
        eS = sp_sec["earnings_yield"].get(s, np.nan)
        if np.isnan(eD): eD = eS
        if np.isnan(eS): eS = eD
        alloc = (wD - wS) * (eD + eS) / 2.0
        selec = (wD + wS) / 2.0 * (eD - eS)
        recs.append((s, wD, wS, eD, eS, alloc, selec))
    out = pd.DataFrame(recs, columns=[
        "sector","w_dax","w_sp","ey_dax","ey_sp","allocation","selection"
    ]).set_index("sector")
    return out.sort_values("allocation", ascending=False)

# ---------------------------------------------------------------------------
# 4. EMBEDDED SNAPSHOT (--offline)
# ---------------------------------------------------------------------------
def _sample(kind):
    if kind == "DAX":
        data = [
            ("SAP",  "Technology",          320, 30, 38, 1.1, 7.5, 6.0),
            ("SIE",  "Industrials",          180, 17, 19, 2.6,11.0, 9.8),
            ("ALV",  "Financial Services",   140, 11, 12, 4.7,30.0,27.0),
            ("DTE",  "Communication Services",170,13, 16, 3.0, 2.2, 1.9),
            ("AIR",  "Industrials",          150, 22, 28, 1.5, 8.5, 7.0),
            ("MUV2", "Financial Services",    70, 10, 11, 3.8,52.0,48.0),
            ("MBG",  "Consumer Cyclical",     55,  6,  6, 7.0, 9.0, 8.5),
            ("BMW",  "Consumer Cyclical",     60,  7,  7, 6.0,12.0,11.0),
            ("BAS",  "Basic Materials",       45, 12, 16, 6.5, 4.0, 3.2),
            ("BAYN", "Healthcare",            30,  6,  9, 1.5, 5.0, 4.0),
            ("IFX",  "Technology",            45, 18, 24, 1.2, 1.9, 1.5),
            ("DBK",  "Financial Services",    35,  7,  8, 3.0, 2.2, 2.0),
            ("RHM",  "Industrials",           90, 35, 45, 0.7,18.0,13.0),
            ("MRK",  "Healthcare",            55, 16, 19, 1.6, 9.5, 8.5),
        ]
    else:
        data = [
            ("AAPL", "Technology",           3400,30,34, 0.5, 8.0, 7.0),
            ("MSFT", "Technology",           3300,32,37, 0.7,14.0,12.0),
            ("NVDA", "Technology",           3300,33,45,0.03, 5.0, 3.5),
            ("AMZN", "Consumer Cyclical",    2200,33,42, 0.0, 7.5, 5.5),
            ("GOOGL","Communication Services",2200,22,25, 0.4,10.0, 8.5),
            ("META", "Communication Services",1500,24,27, 0.3,28.0,24.0),
            ("BRK-B","Financial Services",   1000,22,23, 0.0,22.0,20.0),
            ("LLY",  "Healthcare",            800,35,55, 0.6,28.0,18.0),
            ("JPM",  "Financial Services",    700,14,14, 2.0,19.0,18.0),
            ("XOM",  "Energy",                500,13,14, 3.4, 8.5, 7.8),
            ("UNH",  "Healthcare",            480,17,18, 1.5,30.0,27.0),
            ("JNJ",  "Healthcare",            400,15,17, 3.0,11.0, 9.5),
            ("CAT",  "Industrials",           180,18,19, 1.5,22.0,20.5),
            ("PG",   "Consumer Defensive",   400,24,27, 2.4, 7.0, 6.2),
        ]
    df = pd.DataFrame(data, columns=[
        "ticker","sector","market_cap","forward_pe","trailing_pe",
        "dividend_yield","forward_eps","trailing_eps"]).set_index("ticker")
    df["market_cap"] *= 1e9
    return df

# ---------------------------------------------------------------------------
# 5. CHARTS
# ---------------------------------------------------------------------------
def build_charts(mx, sp, dax_sec, sp_sec, decomp):
    import matplotlib.pyplot as plt
    import matplotlib.gridspec as gridspec

    NAVY  = "#1F2A57"
    INK   = "#26262B"
    MUTE  = "#555555"
    DAX_C = "#C4843C"
    SPX_C = "#2E4A7B"
    GREY  = "#A8A192"

    plt.rcParams.update({
        "font.family":       "DejaVu Sans",
        "text.color":        INK,
        "axes.titlecolor":   NAVY,
        "axes.edgecolor":    "#CCCCCC",
        "axes.labelcolor":   MUTE,
        "xtick.color":       MUTE,
        "ytick.color":       MUTE,
        "axes.titlesize":    13,
        "axes.titleweight":  "bold",
        "figure.facecolor":  "white",
        "axes.facecolor":    "white",
    })

    fig = plt.figure(figsize=(14, 16))
    fig.patch.set_facecolor("white")

    fig.suptitle(
        "DAX 40 vs S&P 500  \u00b7  Where does the valuation gap come from?",
        fontsize=20, fontweight="bold", color=NAVY, y=0.98
    )

    headline = 1 - mx["forward_pe"] / sp["forward_pe"]
    fig.text(
        0.5, 0.955,
        f"DAX {mx['forward_pe']:.1f}x fwd P/E  vs  S&P {sp['forward_pe']:.1f}x  \u00b7  "
        f"~{headline*100:.0f}% headline discount  \u00b7  "
        f"Div yield {mx['dividend_yield']:.1f}% vs {sp['dividend_yield']:.1f}%",
        ha="center", fontsize=11, color=MUTE
    )

    gs = gridspec.GridSpec(2, 2, figure=fig,
                           hspace=0.40, wspace=0.28,
                           left=0.08, right=0.96,
                           top=0.93, bottom=0.07)

    def _style(ax):
        ax.spines[["top", "right"]].set_visible(False)
        ax.grid(color="#E5E5E5", lw=0.8, zorder=0)

    # ------------------------------------------------------------------
    # Panel 1 - Headline Multiples
    # ------------------------------------------------------------------
    ax1 = fig.add_subplot(gs[0, 0])
    _style(ax1); ax1.grid(axis="x", visible=False)

    labels = ["Forward P/E", "Trailing P/E"]
    dvals  = [mx["forward_pe"],  mx["trailing_pe"]]
    svals  = [sp["forward_pe"],  sp["trailing_pe"]]
    x, w   = np.arange(2), 0.35

    ax1.bar(x - w/2, dvals, w, color=DAX_C, label="DAX 40",  zorder=3)
    ax1.bar(x + w/2, svals, w, color=SPX_C, label="S&P 500", zorder=3)
    for xi, v in zip(x - w/2, dvals):
        ax1.text(xi, v + 0.4, f"{v:.1f}x", ha="center", fontsize=11,
                 fontweight="bold", color=DAX_C)
    for xi, v in zip(x + w/2, svals):
        ax1.text(xi, v + 0.4, f"{v:.1f}x", ha="center", fontsize=11,
                 fontweight="bold", color=SPX_C)
    ax1.set_xticks(x); ax1.set_xticklabels(labels)
    ax1.set_ylabel("ratio (x)")
    ax1.set_ylim(0, max(svals) * 1.22)
    ax1.set_title("1. Headline Multiples")
    ax1.legend(frameon=False, fontsize=10)

    # ------------------------------------------------------------------
    # Panel 2 - Sector Composition
    # ------------------------------------------------------------------
    ax2 = fig.add_subplot(gs[0, 1])
    _style(ax2); ax2.grid(axis="y", visible=False)

    all_secs = sorted(
        set(mx["sector_weights"].index) | set(sp["sector_weights"].index),
        key=lambda s: -(mx["sector_weights"].get(s, 0) + sp["sector_weights"].get(s, 0))
    )[:8]
    dw = [mx["sector_weights"].get(s, 0) * 100 for s in all_secs]
    sw = [sp["sector_weights"].get(s, 0) * 100 for s in all_secs]
    y, h = np.arange(len(all_secs)), 0.35

    ax2.barh(y + h/2, dw, h, color=DAX_C, label="DAX 40",  zorder=3)
    ax2.barh(y - h/2, sw, h, color=SPX_C, label="S&P 500", zorder=3)
    ax2.set_yticks(y); ax2.set_yticklabels(all_secs, fontsize=9)
    ax2.invert_yaxis()
    ax2.set_xlabel("index weight (%)")
    ax2.set_title("2. Sector Composition")
    ax2.legend(frameon=False, fontsize=10)

    # ------------------------------------------------------------------
    # Panel 3 - Decomposition Waterfall
    # ------------------------------------------------------------------
    ax3 = fig.add_subplot(gs[1, 0])
    _style(ax3); ax3.grid(axis="x", visible=False)

    ey_sp  = sp["earnings_yield"] * 100
    ey_dax = mx["earnings_yield"] * 100
    alloc  = decomp["allocation"].sum() * 100
    selec  = decomp["selection"].sum()  * 100

    steps = [
        ("S&P 500",   ey_sp,  0,           SPX_C),
        ("+ Mix",     alloc,  ey_sp,       GREY),
        ("+ Cheaper", selec,  ey_sp+alloc, DAX_C),
        ("DAX 40",    ey_dax, 0,           DAX_C),
    ]
    for i, (lab, val, base, col) in enumerate(steps):
        ax3.bar(i, val, bottom=base, color=col, zorder=3,
                width=0.55, edgecolor="white", lw=0.5)
        ytip = base + val + (0.12 if val >= 0 else -0.25)
        sign = "+" if (0 < i < 3 and val >= 0) else ""
        ax3.text(i, ytip, f"{sign}{val:.1f}",
                 ha="center", va="bottom" if val >= 0 else "top",
                 fontsize=11, fontweight="bold", color=INK)

    for i in range(3):
        top = [ey_sp, ey_sp + alloc, ey_dax][i]
        ax3.plot([i+0.28, i+1-0.28], [top, top],
                 color=MUTE, lw=1, ls="--", zorder=2)

    ax3.set_xticks(range(4))
    ax3.set_xticklabels([s[0] for s in steps], fontsize=10)
    ax3.set_ylabel("forward earnings yield (%)")
    ax3.set_ylim(0, ey_dax * 1.22)
    mix_share = alloc / (ey_dax - ey_sp) if (ey_dax - ey_sp) else float("nan")
    ax3.set_title(f"3. Why the DAX is Cheaper\n(sector mix = {mix_share*100:.0f}% of the gap)")

    # ------------------------------------------------------------------
    # Panel 4 - Same Sector, Different Price
    # ------------------------------------------------------------------
    ax4 = fig.add_subplot(gs[1, 1])
    _style(ax4); ax4.grid(axis="y", visible=False)

    common = [s for s in all_secs if s in dax_sec.index and s in sp_sec.index][:7]

    def _pe(tbl, s):
        ey = tbl["earnings_yield"].get(s, np.nan)
        return min(1.0/ey, 60) if (ey and ey > 0) else np.nan

    dpe_vals = [_pe(dax_sec, s) for s in common]
    spe_vals = [_pe(sp_sec,  s) for s in common]
    y, h = np.arange(len(common)), 0.35

    ax4.barh(y + h/2, dpe_vals, h, color=DAX_C, label="DAX 40",  zorder=3)
    ax4.barh(y - h/2, spe_vals, h, color=SPX_C, label="S&P 500", zorder=3)
    for yi, v in zip(y + h/2, dpe_vals):
        if np.isfinite(v):
            ax4.text(v + 0.4, yi, f"{v:.0f}x", va="center", fontsize=9, color=DAX_C)
    for yi, v in zip(y - h/2, spe_vals):
        if np.isfinite(v):
            ax4.text(v + 0.4, yi, f"{v:.0f}x", va="center", fontsize=9, color=SPX_C)

    ax4.set_yticks(y); ax4.set_yticklabels(common, fontsize=9)
    ax4.invert_yaxis()
    ax4.set_xlabel("forward P/E (x)")
    ax4.set_title("4. Same Sector, Different Price")
    ax4.legend(frameon=False, fontsize=10)

    fig.text(
        0.5, 0.012,
        "Cap-weighted, aggregated in earnings-yield space; gap decomposed via "
        "symmetric Brinson attribution. Educational use only - not investment advice.",
        ha="center", fontsize=8, color="#888888"
    )

    plt.tight_layout(rect=[0, 0.02, 1, 0.95])
    plt.show()
# ---------------------------------------------------------------------------
# 6. ORCHESTRATION
# ---------------------------------------------------------------------------
def run(offline=False):
    if offline:
        print("OFFLINE mode — using embedded illustrative snapshot.\n")
        dax = _clean(_sample("DAX"))
        spx = _clean(_sample("SP500"))
    else:
        print("Fetching DAX constituents...")
        dax = fetch_fundamentals(DAX_TICKERS)
        print("Fetching S&P 500 constituents...")
        spx = fetch_fundamentals(fetch_sp500_tickers())

    mx, sp = index_metrics(dax), index_metrics(spx)
    dax_sec, sp_sec = sector_table(dax), sector_table(spx)
    decomp = decompose(dax_sec, sp_sec)
    alloc, selec = decomp["allocation"].sum(), decomp["selection"].sum()
    d_ey = mx["earnings_yield"] - sp["earnings_yield"]
    headline_disc = 1 - mx["forward_pe"] / sp["forward_pe"]
    mix_share     = alloc / d_ey if d_ey else float("nan")
    ey_adj  = mx["earnings_yield"] - alloc
    adj_disc = 1 - (1.0/ey_adj) / sp["forward_pe"]

    # ---- report ----
    print("\n================ INDEX VALUATION ================")
    rep = pd.DataFrame({
        "DAX 40":  [mx["forward_pe"], mx["trailing_pe"], mx["dividend_yield"],
                    mx["eps_growth"]*100, mx["tech_weight"]*100, mx["n"]],
        "S&P 500": [sp["forward_pe"], sp["trailing_pe"], sp["dividend_yield"],
                    sp["eps_growth"]*100, sp["tech_weight"]*100, sp["n"]],
    }, index=["Forward P/E","Trailing P/E","Dividend yield %",
              "Implied EPS growth %","Tech weight %","# names"]).round(2)
    print(rep.to_string())

    print("\n========= GAP DECOMPOSITION (earnings yield) =========")
    print(f"DAX earnings yield exceeds S&P by {d_ey*100:.2f} pts")
    print(f"  allocation (sector mix) : {alloc*100:+.2f} pts  ({mix_share*100:.0f}% of gap)")
    print(f"  selection  (same-sector): {selec*100:+.2f} pts  ({(1-mix_share)*100:.0f}% of gap)")
    print(f"\nHeadline P/E discount        : ~{headline_disc*100:.0f}%")
    print(f"Sector-adjusted P/E discount : ~{adj_disc*100:.0f}%")

    rep.to_csv("valuation_summary.csv")
    decomp.round(6).to_csv("sector_decomposition.csv")
    print("\nTables saved: valuation_summary.csv, sector_decomposition.csv")

    # ---- charts (matplotlib plt.show()) ----
    build_charts(mx, sp, dax_sec, sp_sec, decomp)
    print("\nDone.")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--offline", action="store_true",
                    help="use embedded snapshot instead of live yfinance data")
    args = ap.parse_args()
    run(offline=args.offline)
