"""
Portfolio Crisis Analyzer
=========================
Analyzes historical market crises, performs pattern matching,
and constructs optimal portfolios using Modern Portfolio Theory.

Usage
-----
    python portfolio_crisis_analyzer.py

    # With a FRED API key for macro overlays:
    FRED_API_KEY=your_key python portfolio_crisis_analyzer.py

Dependencies
------------
    pip install yfinance fredapi matplotlib numpy pandas scipy
"""

from __future__ import annotations

import os
import warnings
from dataclasses import dataclass
from datetime import datetime, timedelta
from typing import Optional

import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.optimize import minimize

warnings.filterwarnings("ignore")

# ── Optional third-party imports ──────────────────────────────────────────────

try:
    import yfinance as yf
    HAS_YFINANCE = True
except ImportError:
    HAS_YFINANCE = False
    print("yfinance not installed — using synthetic data. Install with: pip install yfinance")

try:
    from fredapi import Fred
    HAS_FREDAPI = True
except ImportError:
    HAS_FREDAPI = False

# ── Data structures ────────────────────────────────────────────────────────────

@dataclass
class CrisisEvent:
    name: str
    start: str
    end: str
    category: str   # e.g. "Financial", "Health", "Geopolitical", "Tech"
    description: str


@dataclass
class Portfolio:
    weights: dict[str, float]
    expected_return: float
    volatility: float
    sharpe_ratio: float
    category: str = ""


# ── Built-in crisis catalogue ──────────────────────────────────────────────────

CRISIS_EVENTS: list[CrisisEvent] = [
    CrisisEvent("Black Monday 1987",       "1987-10-01", "1987-12-31", "Financial",    "Stock market crash"),
    CrisisEvent("Dot-Com Bubble",          "2000-03-01", "2002-10-31", "Tech",          "Tech sector collapse"),
    CrisisEvent("9/11 Attacks",            "2001-09-01", "2001-12-31", "Geopolitical",  "Terrorist attacks on the US"),
    CrisisEvent("Global Financial Crisis", "2007-10-01", "2009-03-31", "Financial",    "Subprime mortgage meltdown"),
    CrisisEvent("European Debt Crisis",    "2010-04-01", "2012-12-31", "Financial",    "EU sovereign debt crisis"),
    CrisisEvent("China Slowdown",          "2015-06-01", "2016-03-31", "Economic",     "Chinese market crash"),
    CrisisEvent("COVID-19 Pandemic",       "2020-02-01", "2020-04-30", "Health",       "Global pandemic shock"),
    CrisisEvent("2022 Rate Hike Cycle",    "2022-01-01", "2022-12-31", "Financial",    "Fed tightening / inflation surge"),
]

DEFAULT_ASSETS: dict[str, list[str]] = {
    "Equities":      ["SPY", "QQQ", "IWM"],
    "Bonds":         ["TLT", "IEF", "BND"],
    "Commodities":   ["GLD", "SLV", "USO"],
    "International": ["EFA", "EEM"],
    "Real Estate":   ["VNQ"],
    "Cash":          ["SHY"],
}

# ── Analyzer class ─────────────────────────────────────────────────────────────

class CrisisPortfolioAnalyzer:
    """
    Analyzes portfolio behaviour during historical market crises and
    constructs optimal portfolios based on crisis-pattern matching.
    """

    def __init__(
        self,
        assets: Optional[dict[str, list[str]]] = None,
        lookback_years: int = 20,
        fred_api_key: Optional[str] = None,
        risk_free_rate: float = 0.04,
    ) -> None:
        self.asset_groups   = assets or DEFAULT_ASSETS
        self.tickers        = [t for group in self.asset_groups.values() for t in group]
        self.lookback_years = lookback_years
        self.risk_free_rate = risk_free_rate
        self.fred_api_key   = fred_api_key

        self.asset_data: pd.DataFrame = pd.DataFrame()
        self.returns:    pd.DataFrame = pd.DataFrame()
        self.events_df:  pd.DataFrame = pd.DataFrame()
        self.fred_data:  pd.DataFrame = pd.DataFrame()

        self._load_events()

    # ── Data loading ───────────────────────────────────────────────────────────

    def _load_events(self) -> None:
        """Populate events_df from the built-in crisis catalogue."""
        records = [
            {
                "Event":       e.name,
                "Start":       pd.to_datetime(e.start),
                "End":         pd.to_datetime(e.end),
                "Category":    e.category,
                "Description": e.description,
            }
            for e in CRISIS_EVENTS
        ]
        self.events_df = pd.DataFrame(records)

    def load_asset_data(self) -> bool:
        """Download historical price data via yfinance, or generate synthetic fallback."""
        if not HAS_YFINANCE:
            self._generate_synthetic_data()
            return True

        end   = datetime.today()
        start = end - timedelta(days=365 * self.lookback_years)
        try:
            raw = yf.download(self.tickers, start=start, end=end,
                              auto_adjust=True, progress=False)
            if raw.empty:
                raise ValueError("Empty download result")
            prices          = raw["Close"] if "Close" in raw.columns else raw
            self.asset_data = prices.dropna(axis=1, how="all").ffill()
            self.returns    = self.asset_data.pct_change().dropna()
            print(f"Loaded {len(self.asset_data.columns)} assets, "
                  f"{len(self.asset_data)} trading days.")
            return True
        except Exception as exc:
            print(f"Download failed ({exc}), falling back to synthetic data.")
            self._generate_synthetic_data()
            return True

    def _generate_synthetic_data(self) -> None:
        """Generate realistic synthetic price series for offline / demo use."""
        rng  = np.random.default_rng(42)
        days = 252 * self.lookback_years
        idx  = pd.bdate_range(end=datetime.today(), periods=days)

        # Approximate annualised (return, volatility) per ticker
        params: dict[str, tuple[float, float]] = {
            "SPY": (0.10, 0.16), "QQQ": (0.14, 0.22), "IWM": (0.09, 0.20),
            "TLT": (0.03, 0.14), "IEF": (0.02, 0.07), "BND": (0.02, 0.05),
            "GLD": (0.06, 0.15), "SLV": (0.04, 0.25), "USO": (0.02, 0.35),
            "EFA": (0.07, 0.17), "EEM": (0.08, 0.22),
            "VNQ": (0.09, 0.20), "SHY": (0.01, 0.01),
        }
        data = {}
        for ticker in self.tickers:
            mu, sigma       = params.get(ticker, (0.06, 0.18))
            daily_mu        = mu / 252
            daily_sigma     = sigma / np.sqrt(252)
            log_returns     = rng.normal(daily_mu - 0.5 * daily_sigma ** 2, daily_sigma, days)
            data[ticker]    = 100.0 * np.exp(np.cumsum(log_returns))

        self.asset_data = pd.DataFrame(data, index=idx)
        self.returns    = self.asset_data.pct_change().dropna()
        print(f"Generated synthetic data for {len(self.tickers)} assets "
              f"({self.lookback_years} years).")

    def load_fred_data(self) -> bool:
        """Load key macroeconomic series from FRED."""
        if not HAS_FREDAPI:
            print("fredapi not installed — skipping FRED data. Install with: pip install fredapi")
            return False
        if not self.fred_api_key:
            print("No FRED API key provided — skipping FRED data.")
            return False

        series = {
            "GDP_Growth":     "A191RL1Q225SBEA",
            "Unemployment":   "UNRATE",
            "CPI":            "CPIAUCSL",
            "Fed_Funds_Rate": "FEDFUNDS",
            "VIX":            "VIXCLS",
            "10Y_Yield":      "GS10",
            "Yield_Spread":   "T10Y2Y",
            "Credit_Spread":  "BAMLH0A0HYM2",
        }
        try:
            fred   = Fred(api_key=self.fred_api_key)
            frames = {}
            for name, sid in series.items():
                try:
                    frames[name] = fred.get_series(sid)
                except Exception:
                    pass
            if frames:
                self.fred_data = pd.DataFrame(frames).resample("ME").last().ffill()
                print(f"Loaded {len(self.fred_data.columns)} FRED series.")
                return True
        except Exception as exc:
            print(f"FRED load failed: {exc}")
        return False

    # ── Crisis-window helpers ─────────────────────────────────────────────────

    def get_crisis_returns(self) -> pd.DataFrame:
        """Total return (%) for each asset during every crisis window."""
        if self.asset_data.empty:
            return pd.DataFrame()

        rows = []
        for _, ev in self.events_df.iterrows():
            mask   = (self.asset_data.index >= ev["Start"]) & (self.asset_data.index <= ev["End"])
            window = self.asset_data.loc[mask]
            if len(window) < 5:
                continue
            ret              = (window.iloc[-1] / window.iloc[0] - 1) * 100
            ret["Event"]     = ev["Event"]
            ret["Category"]  = ev["Category"]
            rows.append(ret)

        return pd.DataFrame(rows).set_index("Event") if rows else pd.DataFrame()

    # ── Pattern matching ──────────────────────────────────────────────────────

    def _compute_features(self, returns: pd.DataFrame) -> pd.Series:
        """Summarise a return window into a feature vector."""
        feats: dict[str, float] = {}
        for col in returns.columns:
            s = returns[col].dropna()
            if s.empty:
                continue
            cum = s.cumsum()
            feats[f"{col}_mean"]     = s.mean()
            feats[f"{col}_std"]      = s.std()
            feats[f"{col}_skew"]     = s.skew()
            feats[f"{col}_drawdown"] = float((cum.cummax() - cum).max())
        return pd.Series(feats)

    def _crisis_feature_vectors(self) -> dict[str, pd.Series]:
        """Build one feature vector per historical crisis."""
        vectors: dict[str, pd.Series] = {}
        for _, ev in self.events_df.iterrows():
            mask   = (self.returns.index >= ev["Start"]) & (self.returns.index <= ev["End"])
            window = self.returns.loc[mask]
            if len(window) >= 10:
                vectors[ev["Event"]] = self._compute_features(window)
        return vectors

    def find_closest_crisis(
        self, window_returns: pd.DataFrame
    ) -> tuple[str, str, float]:
        """
        Return (event_name, category, cosine_similarity) for the closest
        historical crisis match.
        """
        query          = self._compute_features(window_returns)
        crisis_vectors = self._crisis_feature_vectors()
        if not crisis_vectors:
            return "Unknown", "Unknown", 0.0

        best_event, best_score = "Unknown", -np.inf
        for event_name, vec in crisis_vectors.items():
            common = query.index.intersection(vec.index)
            if common.empty:
                continue
            q, v   = query[common].fillna(0), vec[common].fillna(0)
            norm   = np.linalg.norm(q) * np.linalg.norm(v)
            score  = float(np.dot(q, v) / norm) if norm > 0 else 0.0
            if score > best_score:
                best_score, best_event = score, event_name

        cat_mask = self.events_df["Event"] == best_event
        category = self.events_df.loc[cat_mask, "Category"].values
        category = category[0] if len(category) else "Unknown"
        return best_event, category, best_score

    def validate_pattern_matching(
        self, window_days: int = 60
    ) -> tuple[float, Optional[pd.DataFrame]]:
        """
        Walk-forward validation: for each crisis, use only the first
        `window_days` of returns and check whether the model retrieves
        that same crisis.

        Returns
        -------
        accuracy : float
        results  : DataFrame with columns
                   [Event, Actual_Category, Top_Match, Score, Is_Correct]
        """
        results = []
        for _, ev in self.events_df.iterrows():
            mask   = (self.returns.index >= ev["Start"]) & (self.returns.index <= ev["End"])
            window = self.returns.loc[mask].iloc[:window_days]
            if len(window) < 10:
                continue
            top_match, _, score = self.find_closest_crisis(window)
            results.append({
                "Event":           ev["Event"],
                "Actual_Category": ev["Category"],
                "Top_Match":       top_match,
                "Score":           round(score, 4),
                "Is_Correct":      top_match == ev["Event"],
            })

        if not results:
            return 0.0, None

        df       = pd.DataFrame(results)
        accuracy = float(df["Is_Correct"].mean())
        return accuracy, df

    # ── Portfolio optimisation ────────────────────────────────────────────────

    def _portfolio_stats(
        self,
        weights: np.ndarray,
        mean_returns: pd.Series,
        cov: pd.DataFrame,
    ) -> tuple[float, float, float]:
        ret    = float(weights @ mean_returns) * 252
        vol    = float(np.sqrt(weights @ cov.values @ weights)) * np.sqrt(252)
        sharpe = (ret - self.risk_free_rate) / vol if vol > 0 else 0.0
        return ret, vol, sharpe

    def find_optimal_portfolio(self, crisis_category: str) -> Optional[Portfolio]:
        """
        Compute the maximum-Sharpe portfolio using returns observed during
        crises of `crisis_category`.  Falls back to the full history if
        category windows are too short.
        """
        if self.returns.empty:
            return None

        cat_events = self.events_df[self.events_df["Category"] == crisis_category]
        windows    = []
        for _, ev in cat_events.iterrows():
            mask = (self.returns.index >= ev["Start"]) & (self.returns.index <= ev["End"])
            windows.append(self.returns.loc[mask])

        crisis_rets = pd.concat(windows) if windows else self.returns
        if len(crisis_rets) < 20:
            crisis_rets = self.returns

        mean_r = crisis_rets.mean()
        cov    = crisis_rets.cov()
        n      = len(crisis_rets.columns)

        def neg_sharpe(w: np.ndarray) -> float:
            _, _, s = self._portfolio_stats(w, mean_r, cov)
            return -s

        result = minimize(
            neg_sharpe,
            x0          = np.ones(n) / n,
            method      = "SLSQP",
            bounds      = [(0.0, 0.40)] * n,   # max 40 % per asset
            constraints = [{"type": "eq", "fun": lambda w: w.sum() - 1}],
            options     = {"maxiter": 1000, "ftol": 1e-9},
        )
        if not result.success:
            return None

        ret, vol, sharpe = self._portfolio_stats(result.x, mean_r, cov)
        return Portfolio(
            weights         = dict(zip(crisis_rets.columns, result.x.round(4))),
            expected_return = round(ret,    4),
            volatility      = round(vol,    4),
            sharpe_ratio    = round(sharpe, 4),
            category        = crisis_category,
        )

    # ── Visualisations ────────────────────────────────────────────────────────

    def plot_optimal_portfolio(
        self, portfolio: Portfolio, title: str = "Optimal Portfolio"
    ) -> None:
        """Bar chart of portfolio weights alongside a summary-stats table."""
        weights = {t: w for t, w in portfolio.weights.items() if w > 0.001}
        if not weights:
            print("No significant weights to plot.")
            return

        fig, (ax_bar, ax_tbl) = plt.subplots(1, 2, figsize=(14, 6))
        fig.suptitle(title, fontsize=14, fontweight="bold")

        # Horizontal bar chart
        tickers = list(weights.keys())
        vals    = [weights[t] * 100 for t in tickers]
        colors  = plt.cm.RdYlGn(np.linspace(0.2, 0.8, len(tickers)))
        bars    = ax_bar.barh(tickers, vals, color=colors, edgecolor="white", linewidth=0.8)
        ax_bar.bar_label(bars, fmt="%.1f%%", padding=3, fontsize=9)
        ax_bar.set_xlabel("Weight (%)")
        ax_bar.set_title("Asset Allocation")
        ax_bar.set_xlim(0, max(vals) * 1.25)
        ax_bar.invert_yaxis()

        # Stats table
        ax_tbl.axis("off")
        stats = [
            ["Expected Return",  f"{portfolio.expected_return * 100:.2f}%"],
            ["Volatility",       f"{portfolio.volatility * 100:.2f}%"],
            ["Sharpe Ratio",     f"{portfolio.sharpe_ratio:.2f}"],
            ["Crisis Category",  portfolio.category],
            ["# Holdings",       str(sum(1 for w in weights.values() if w > 0.001))],
        ]
        tbl = ax_tbl.table(
            cellText  = stats,
            colLabels = ["Metric", "Value"],
            loc       = "center",
            cellLoc   = "left",
        )
        tbl.auto_set_font_size(False)
        tbl.set_fontsize(11)
        tbl.scale(1.4, 2.0)
        ax_tbl.set_title("Portfolio Summary", pad=20)

        plt.tight_layout()
        fname = f"optimal_portfolio_{portfolio.category.lower().replace(' ', '_')}.png"
        plt.savefig(fname, dpi=150, bbox_inches="tight")
        plt.show()
        print(f"Saved: {fname}")

    def plot_historical_comparison(self, normalize: bool = True) -> None:
        """
        Line graph showing how a representative set of assets performed
        during each historical crisis, indexed to 100 at the crisis start
        for easy side-by-side comparison.
        """
        if self.asset_data.empty or self.events_df.empty:
            print("No data available for historical comparison.")
            return

        # Keep the chart readable — up to 5 representative tickers
        preferred  = ["SPY", "TLT", "GLD", "QQQ", "EEM"]
        available  = [t for t in preferred if t in self.asset_data.columns]
        if not available:
            available = self.asset_data.columns[:5].tolist()

        n_events = len(self.events_df)
        cols     = 3
        rows     = (n_events + cols - 1) // cols

        fig, axes = plt.subplots(rows, cols, figsize=(18, rows * 4))
        axes      = np.array(axes).flatten()
        fig.suptitle(
            "Asset Performance During Historical Crises\n"
            "(Indexed to 100 at crisis start)" if normalize else
            "Asset Performance During Historical Crises",
            fontsize=14, fontweight="bold",
        )

        colors = plt.cm.tab10(np.linspace(0, 1, len(available)))

        for idx, (_, ev) in enumerate(self.events_df.iterrows()):
            ax     = axes[idx]
            mask   = (self.asset_data.index >= ev["Start"]) & \
                     (self.asset_data.index <= ev["End"])
            window = self.asset_data.loc[mask, available].dropna(how="all")

            if window.empty:
                ax.text(0.5, 0.5, "No data available",
                        ha="center", va="center", transform=ax.transAxes, color="grey")
                ax.set_title(f"{ev['Event']}\n({ev['Category']})", fontsize=9)
                ax.axis("off")
                continue

            plot_data = window / window.iloc[0] * 100 if normalize else window

            for ticker, color in zip(available, colors):
                if ticker in plot_data.columns and not plot_data[ticker].isna().all():
                    ax.plot(plot_data.index, plot_data[ticker],
                            label=ticker, color=color, linewidth=1.8)

            baseline = 100 if normalize else float(window.mean().mean())
            ax.axhline(baseline, color="grey", linestyle="--", linewidth=0.8, alpha=0.6)

            ax.set_title(f"{ev['Event']}\n({ev['Category']})",
                         fontsize=9, fontweight="bold")
            ax.xaxis.set_major_formatter(mdates.DateFormatter("%b '%y"))
            ax.xaxis.set_major_locator(mdates.MonthLocator(interval=3))
            plt.setp(ax.xaxis.get_majorticklabels(), rotation=35, ha="right", fontsize=7)
            ax.set_ylabel("Indexed Price" if normalize else "Price", fontsize=8)
            ax.grid(True, alpha=0.3)

            if idx == 0:
                ax.legend(fontsize=7, loc="lower left")

        for i in range(n_events, len(axes)):
            axes[i].set_visible(False)

        plt.tight_layout()
        plt.savefig("historical_crisis_comparison.png", dpi=150, bbox_inches="tight")
        plt.show()
        print("Saved: historical_crisis_comparison.png")

    def plot_crisis_heatmap(self) -> None:
        """Heatmap of total asset returns (%) across all crisis windows."""
        crisis_returns = self.get_crisis_returns()
        if crisis_returns.empty:
            print("No crisis return data available for heatmap.")
            return

        numeric = crisis_returns.drop(columns=["Category"], errors="ignore").astype(float)
        vmax    = max(abs(float(numeric.values.min())), abs(float(numeric.values.max())))

        fig, ax = plt.subplots(figsize=(16, 6))
        im      = ax.imshow(numeric.values, aspect="auto", cmap="RdYlGn",
                            vmin=-vmax, vmax=vmax)
        ax.set_xticks(range(len(numeric.columns)))
        ax.set_xticklabels(numeric.columns, rotation=45, ha="right", fontsize=8)
        ax.set_yticks(range(len(numeric.index)))
        ax.set_yticklabels(numeric.index, fontsize=9)
        plt.colorbar(im, ax=ax, label="Total Return (%)")
        ax.set_title("Asset Returns During Historical Crises (%)", fontweight="bold")

        for i in range(len(numeric.index)):
            for j in range(len(numeric.columns)):
                val = numeric.values[i, j]
                ax.text(j, i, f"{val:.0f}%", ha="center", va="center",
                        fontsize=7, color="black")

        plt.tight_layout()
        plt.savefig("crisis_heatmap.png", dpi=150, bbox_inches="tight")
        plt.show()
        print("Saved: crisis_heatmap.png")


# ── Top-level runner ───────────────────────────────────────────────────────────

def run_sample_analysis(
    fred_api_key: Optional[str] = None,
) -> CrisisPortfolioAnalyzer:
    """
    End-to-end demo:
      1. Load asset data  (live via yfinance, or synthetic fallback)
      2. Optionally pull FRED macro indicators
      3. Plot historical crisis comparison line graphs
      4. Plot crisis return heatmap
      5. Build optimal portfolio for the most-represented crisis category
      6. Walk-forward validate pattern-matching accuracy
    """
    print("=" * 62)
    print("  Crisis Portfolio Analyzer")
    print("=" * 62)

    analyzer = CrisisPortfolioAnalyzer(fred_api_key=fred_api_key)
    analyzer.load_asset_data()

    if fred_api_key:
        analyzer.load_fred_data()

    # ── Step 1: Historical line-graph comparison ───────────────────────────
    print("\n[1/4] Plotting historical crisis comparison…")
    analyzer.plot_historical_comparison(normalize=True)

    # ── Step 2: Crisis return heatmap ─────────────────────────────────────
    print("\n[2/4] Plotting crisis return heatmap…")
    analyzer.plot_crisis_heatmap()

    # ── Step 3: Optimal portfolio for the most common crisis type ─────────
    print("\n[3/4] Building optimal portfolio…")
    top_crisis_type = analyzer.events_df["Category"].value_counts().idxmax()
    print(f"      Top crisis category: {top_crisis_type}")

    portfolio = analyzer.find_optimal_portfolio(top_crisis_type)
    if portfolio:
        print(f"\n  Optimal Portfolio — {top_crisis_type} crises")
        print(f"  Expected Return : {portfolio.expected_return * 100:.2f}%")
        print(f"  Volatility      : {portfolio.volatility * 100:.2f}%")
        print(f"  Sharpe Ratio    : {portfolio.sharpe_ratio:.2f}")
        print("\n  Top holdings:")
        for ticker, w in sorted(portfolio.weights.items(), key=lambda x: -x[1]):
            if w > 0.001:
                bar = "█" * int(w * 40)
                print(f"    {ticker:<6} {w * 100:>5.1f}%  {bar}")
        analyzer.plot_optimal_portfolio(portfolio, f"Optimal Portfolio — {top_crisis_type} Crises")
    else:
        print("  Could not compute optimal portfolio.")

    # ── Step 4: Pattern-matching validation ───────────────────────────────
    print("\n[4/4] Validating pattern matching…")
    if len(analyzer.asset_data) > 0 and len(analyzer.events_df) > 5:
        accuracy, results = analyzer.validate_pattern_matching()
        if results is not None and not results.empty:
            print(f"\n  Walk-Forward Accuracy: {accuracy * 100:.1f}%\n")
            # Formatted table
            header = (
                f"  {'Event':<30} {'Actual':^16} {'Top Match':<30} "
                f"{'Score':>7}  {'OK':>4}"
            )
            print(header)
            print("  " + "-" * (len(header) - 2))
            for _, row in results.head(10).iterrows():
                mark = "✓" if row["Is_Correct"] else "✗"
                print(
                    f"  {row['Event']:<30} {row['Actual_Category']:^16} "
                    f"{row['Top_Match']:<30} {row['Score']:>7.4f}  {mark:>4}"
                )
    else:
        print("  Not enough data for pattern-matching validation.")

    print("\n" + "=" * 62)
    print("  Analysis complete.")
    print("=" * 62)
    return analyzer


# ── Entry point ────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    # Pass a FRED API key via the environment variable FRED_API_KEY,
    # or replace None below with your key string.
    # Leave as None to run fully on synthetic / yfinance data.
    fred_api_key = os.getenv("FRED_API_KEY")   # e.g. export FRED_API_KEY=abc123
    run_sample_analysis(fred_api_key)
