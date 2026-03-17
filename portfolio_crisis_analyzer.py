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
    category: str
    severity: int          # 1–5
    duration_months: float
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
    # ── Pre-20th century ──────────────────────────────────────────────────────
    CrisisEvent("Panic of 1857",                    "1857-08-24", "1858-12-31", "Financial Crisis",      4,   16,    "Collapse triggered by failure of Ohio Life Insurance and Trust Co."),
    CrisisEvent("Civil War Economic Crisis",        "1861-04-12", "1865-04-09", "War Economy",           4,   48,    "Economic disruption from American Civil War with inflation and bond crisis"),
    CrisisEvent("Panic of 1873",                    "1873-09-18", "1879-03-31", "Depression",            5,   65,    "Jay Cooke & Co. failure led to bank closures and railroad bankruptcies"),
    CrisisEvent("Panic of 1884",                    "1884-05-06", "1884-08-07", "Financial Crisis",      3,    3,    "Multiple bank failures after Marine National Bank collapse"),
    CrisisEvent("Panic of 1893",                    "1893-05-05", "1896-06-30", "Depression",            4,   38,    "Railroad bankruptcies and bank runs during silver crisis"),
    CrisisEvent("Panic of 1907",                    "1907-10-14", "1908-06-01", "Financial Crisis",      4,    9,    "The Knickerbocker Crisis with J.P. Morgan intervention"),
    # ── Early 20th century ────────────────────────────────────────────────────
    CrisisEvent("Post-WWI Recession",               "1918-08-01", "1919-03-31", "Recession",             3,    7,    "Post-war economic contraction with rapid inflation"),
    CrisisEvent("Depression of 1920-21",            "1920-01-01", "1921-07-31", "Depression",            3,   18,    "Severe post-war deflation and unemployment"),
    CrisisEvent("British Return to Gold Standard",  "1925-04-28", "1931-09-20", "Currency Crisis",       3,   77,    "UK's deflationary return to gold standard pre-Depression"),
    CrisisEvent("Wall Street Crash of 1929",        "1929-10-24", "1929-11-13", "Stock Market Crash",    5,    1,    "Black Thursday through Black Tuesday market crash"),
    CrisisEvent("Great Depression",                 "1929-10-24", "1939-12-31", "Depression",            5,  120,    "Stock market crash leading to prolonged economic collapse"),
    CrisisEvent("U.S. Banking Crisis of 1930-33",   "1930-11-01", "1933-03-06", "Banking Crisis",        5,   29,    "Wave of bank failures culminating in banking holiday"),
    CrisisEvent("Britain Abandons Gold Standard",   "1931-09-21", "1931-12-31", "Currency Crisis",       4,    3,    "UK suspension of gold standard during Depression"),
    CrisisEvent("Roosevelt Recession",              "1937-05-01", "1938-06-30", "Recession",             3,   13,    "Economic contraction during late Depression"),
    # ── Mid 20th century ──────────────────────────────────────────────────────
    CrisisEvent("Bretton Woods Agreement",          "1944-07-22", "1971-08-15", "Monetary System",       3,  325,    "Fixed exchange rate system created post-WWII"),
    CrisisEvent("Post-WWII Recession",              "1945-02-01", "1945-10-31", "Recession",             2,    8,    "Economic adjustment after wartime economy"),
    CrisisEvent("1957-58 Recession",                "1957-08-01", "1958-04-30", "Recession",             3,    8,    "Sharp economic contraction with 7.5% unemployment"),
    CrisisEvent("Cuban Missile Crisis",             "1962-10-16", "1962-10-28", "Geopolitical",          2,    0.4,  "Market reaction to nuclear standoff between US and USSR"),
    CrisisEvent("Nixon Shock",                      "1971-08-15", "1971-12-31", "Currency Crisis",       3,    4,    "End of dollar's convertibility to gold"),
    CrisisEvent("1973 Oil Crisis",                  "1973-10-17", "1974-03-31", "Oil Shock",             4,    5,    "OPEC embargo quadrupled oil prices"),
    CrisisEvent("Stagflation Period",               "1974-01-01", "1980-12-31", "Inflation Crisis",      4,   84,    "Persistent high inflation and low growth period"),
    # ── 1980s ─────────────────────────────────────────────────────────────────
    CrisisEvent("Volcker Recession",                "1981-07-01", "1982-11-30", "Recession",             4,   16,    "Recession caused by Fed interest rate hikes to combat inflation"),
    CrisisEvent("Latin American Debt Crisis",       "1982-08-01", "1989-12-31", "Sovereign Debt Crisis", 4,   88,    "Developing nations unable to repay dollar-denominated debt"),
    CrisisEvent("Savings & Loan Crisis",            "1986-01-01", "1995-12-31", "Banking Crisis",        3,  120,    "Widespread failures in S&L industry"),
    CrisisEvent("Black Monday",                     "1987-10-19", "1987-10-19", "Stock Market Crash",    4,    0.03, "Largest one-day percentage drop in DJIA history"),
    CrisisEvent("Japanese Asset Bubble Collapse",   "1989-12-29", "2003-04-28", "Asset Bubble",          4,  160,    "Collapse of Japanese stock market and real estate prices"),
    # ── 1990s ─────────────────────────────────────────────────────────────────
    CrisisEvent("Sterling Crisis / Black Wednesday","1992-09-16", "1992-09-16", "Currency Crisis",       3,    0.03, "UK pound forced out of European Exchange Rate Mechanism"),
    CrisisEvent("Mexican Peso Crisis",              "1994-12-20", "1995-12-31", "Currency Crisis",       4,   12,    "Sudden devaluation of Mexican peso"),
    CrisisEvent("Asian Financial Crisis",           "1997-07-01", "1998-12-31", "Currency Crisis",       4,   18,    "Currency collapses across Thailand, Indonesia, South Korea"),
    CrisisEvent("Russian Financial Crisis",         "1998-08-01", "1999-02-28", "Sovereign Default",     4,    6,    "Russian debt default led to LTCM hedge fund collapse"),
    CrisisEvent("Brazilian Real Crisis",            "1999-01-13", "1999-02-28", "Currency Crisis",       3,    1.5,  "Brazilian currency devaluation"),
    CrisisEvent("Y2K Scare",                        "1999-12-01", "2000-01-15", "Market Stress",         1,    1.5,  "Concerns about year 2000 computer issues"),
    # ── 2000s ─────────────────────────────────────────────────────────────────
    CrisisEvent("Dot-com Bubble Burst",             "2000-03-10", "2002-10-09", "Asset Bubble",          4,   31,    "NASDAQ collapse from tech stock speculation"),
    CrisisEvent("September 11 Attacks",             "2001-09-11", "2001-09-21", "Geopolitical",          4,    0.3,  "Market reaction to terrorist attacks on US"),
    CrisisEvent("Argentina Default",                "2001-12-23", "2002-01-31", "Sovereign Default",     4,    1.3,  "Argentina's default on $132 billion in debt"),
    CrisisEvent("US Housing Bubble",                "2002-01-01", "2006-12-31", "Asset Bubble",          4,   60,    "Rapid home price appreciation before 2008 crash"),
    CrisisEvent("Second Iraq War",                  "2003-03-20", "2003-05-01", "Geopolitical",          2,    1.5,  "Market reaction to invasion of Iraq"),
    CrisisEvent("Global Financial Crisis",          "2007-12-01", "2009-06-30", "Financial Crisis",      5,   18,    "Housing bubble collapse led to banking crisis"),
    CrisisEvent("Lehman Brothers Bankruptcy",       "2008-09-15", "2008-10-15", "Financial Crisis",      5,    1,    "Key event in Global Financial Crisis"),
    # ── 2010s ─────────────────────────────────────────────────────────────────
    CrisisEvent("Flash Crash",                      "2010-05-06", "2010-05-06", "Market Disruption",     3,    0.003,"Dow briefly dropped 9% in minutes before recovery"),
    CrisisEvent("European Debt Crisis",             "2010-01-01", "2012-12-31", "Sovereign Debt Crisis", 4,   36,    "Sovereign debt crisis in eurozone periphery"),
    CrisisEvent("Greek Debt Crisis",                "2010-04-23", "2018-08-20", "Sovereign Debt Crisis", 4,  100,    "Series of Greek bailouts and restructurings"),
    CrisisEvent("US Debt Ceiling Crisis 2011",      "2011-07-01", "2011-08-31", "Political Crisis",      3,    2,    "Political standoff over US government debt limit"),
    CrisisEvent("Taper Tantrum",                    "2013-05-22", "2013-12-31", "Monetary Policy",       2,    7,    "Market reaction to Fed announcement about reducing QE"),
    CrisisEvent("Oil Price Collapse",               "2014-06-01", "2016-02-11", "Commodity Crash",       3,   20,    "Oil prices collapsed from $110 to below $30"),
    CrisisEvent("Chinese Stock Market Crash",       "2015-06-12", "2015-08-24", "Stock Market Crash",    3,    2.5,  "Shanghai Composite Index lost 40% in 2.5 months"),
    CrisisEvent("Yuan Devaluation",                 "2015-08-11", "2015-12-31", "Currency Crisis",       3,    4.5,  "Surprise devaluation of Chinese yuan"),
    CrisisEvent("Brexit Referendum",                "2016-06-23", "2016-12-31", "Political Crisis",      3,    6,    "Market reaction to UK vote to leave EU"),
    # ── 2020s ─────────────────────────────────────────────────────────────────
    CrisisEvent("COVID-19 Pandemic",                "2020-02-01", "2020-04-30", "Pandemic",              5,    2,    "Global economic shutdown due to COVID-19 pandemic"),
    CrisisEvent("Inflation Surge",                  "2021-03-01", "2022-06-30", "Inflation Crisis",      4,   15,    "Post-pandemic inflation reaching 40-year highs"),
    CrisisEvent("China Real Estate Crisis",         "2021-09-01", "2023-12-31", "Real Estate Crisis",    4,   28,    "Evergrande and broader Chinese property sector debt crisis"),
    CrisisEvent("Cryptocurrency Crash",             "2022-05-01", "2022-11-30", "Market Crash",          3,    7,    "Collapse of cryptocurrency market and FTX exchange"),
    CrisisEvent("Ukraine War",                      "2022-02-24", "2023-12-31", "Geopolitical",          3,   22,    "Market impact of Russia-Ukraine conflict"),
    CrisisEvent("2023 Banking Crisis",              "2023-03-10", "2023-05-31", "Banking Crisis",        3,    3,    "Failures of SVB, Signature Bank and Credit Suisse"),
    CrisisEvent("2023 US Debt Ceiling Crisis",      "2023-05-01", "2023-06-05", "Political Crisis",      2,    1.2,  "Political standoff over US government debt limit"),
    CrisisEvent("2024 Middle East Conflict",        "2023-10-07", "2024-03-11", "Geopolitical",          3,    5,    "Market impact of Israel-Hamas war and regional tensions"),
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
                "Event":            e.name,
                "Start":            pd.to_datetime(e.start),
                "End":              pd.to_datetime(e.end),
                "Category":         e.category,
                "Severity":         e.severity,
                "Duration_Months":  e.duration_months,
                "Description":      e.description,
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
