#!/usr/bin/env python3
"""
S&P 500 每日 200 日收盤新高篩選與 GICS 類股強勢度統計腳本
===========================================================
功能：
1. 自動抓取（並快取）S&P 500 成分股與 GICS 11 大產業／細分行業分類。
2. 透過 yfinance 分批下載近一年還原收盤價（Adjusted Close）與成交量。
3. 篩選出最新交易日收盤價創 200 個交易日新高的個股。
4. 統計 GICS 大分類（Sector）與細分行業（Sub-Industry）的創高家數與創高比例（Breadth %）。
5. 預留台股供應鏈／概念股對照表（tw_mapping.csv）掛載介面，並將每日結果存檔與累積歷史紀錄。

安裝必要套件：
    pip install pandas yfinance requests lxml

執行方式：
    python sp500_200d_high_scanner.py
    python sp500_200d_high_scanner.py --lookback 200 --min-dollar-vol 20 --tw-map tw_mapping.csv
"""

from __future__ import annotations

import argparse
import io
import time
from datetime import datetime, timedelta
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import pandas as pd
import requests
import yfinance as yf

WIKI_SP500_URL = "https://en.wikipedia.org/wiki/List_of_S%26P_500_companies"
HTTP_HEADERS = {
    "User-Agent": (
        "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
        "AppleWebKit/537.36 (KHTML, like Gecko) "
        "Chrome/124.0.0.0 Safari/537.36"
    )
}


def fetch_sp500_constituents(
    cache_path: Path,
    cache_days: int = 30,
    force_refresh: bool = False,
) -> pd.DataFrame:
    """從維基百科抓取 S&P 500 成分股與 GICS 分類，並以本地 CSV 快取。"""
    if (
        not force_refresh
        and cache_path.exists()
        and datetime.fromtimestamp(cache_path.stat().st_mtime)
        >= datetime.now() - timedelta(days=cache_days)
    ):
        print(f"[INFO] 讀取本地快取的 S&P 500 成分股清單：{cache_path}")
        return pd.read_csv(cache_path)

    print("[INFO] 正在從維基百科更新 S&P 500 成分股與 GICS 分類...")
    resp = requests.get(WIKI_SP500_URL, headers=HTTP_HEADERS, timeout=20)
    resp.raise_for_status()

    tables = pd.read_html(io.StringIO(resp.text))
    df = tables[0][["Symbol", "Security", "GICS Sector", "GICS Sub-Industry"]].copy()
    df["Symbol_Original"] = df["Symbol"].astype(str).str.strip()
    # Yahoo Finance 以連字號取代點號（例如 BRK.B -> BRK-B, BF.B -> BF-B）
    df["Symbol"] = df["Symbol_Original"].str.replace(".", "-", regex=False)
    df = df.drop_duplicates(subset=["Symbol"]).reset_index(drop=True)

    cache_path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(cache_path, index=False, encoding="utf-8-sig")
    print(f"[INFO] 已取得 {len(df)} 檔成分股並快取至 {cache_path}")
    return df


def download_price_history(
    tickers: List[str],
    period: str = "1y",
    batch_size: int = 100,
    pause_sec: float = 1.0,
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """分批下載還原收盤價（Close）與成交量（Volume），降低 Yahoo Finance 限流風險。"""
    close_frames: List[pd.DataFrame] = []
    vol_frames: List[pd.DataFrame] = []
    total_batches = (len(tickers) + batch_size - 1) // batch_size

    for idx in range(0, len(tickers), batch_size):
        batch = tickers[idx : idx + batch_size]
        batch_no = idx // batch_size + 1
        print(f"[INFO] 下載歷史股價中（第 {batch_no}/{total_batches} 批，共 {len(batch)} 檔）...")

        data = yf.download(
            tickers=batch,
            period=period,
            interval="1d",
            auto_adjust=True,
            progress=False,
            threads=True,
        )

        if data.empty:
            continue

        if isinstance(data.columns, pd.MultiIndex):
            if "Close" in data.columns.get_level_values(0):
                close_df = data["Close"].copy()
                vol_df = data["Volume"].copy()
            else:
                close_df = data.xs("Close", axis=1, level=-1).copy()
                vol_df = data.xs("Volume", axis=1, level=-1).copy()
        else:
            # 僅單一標的時，yfinance 回傳單層欄位
            ticker_name = batch[0]
            close_df = data[["Close"]].rename(columns={"Close": ticker_name})
            vol_df = data[["Volume"]].rename(columns={"Volume": ticker_name})

        close_frames.append(close_df)
        vol_frames.append(vol_df)

        if batch_no < total_batches:
            time.sleep(pause_sec)

    if not close_frames:
        raise RuntimeError("無法取得任何股價資料，請檢查網路連線或 yfinance 版本。")

    all_close = pd.concat(close_frames, axis=1)
    all_vol = pd.concat(vol_frames, axis=1)
    # 去除重複欄位並依日期排序
    all_close = all_close.loc[:, ~all_close.columns.duplicated()].sort_index()
    all_vol = all_vol.loc[:, ~all_vol.columns.duplicated()].sort_index()
    return all_close, all_vol


def screen_n_day_highs(
    constituents: pd.DataFrame,
    close_df: pd.DataFrame,
    vol_df: pd.DataFrame,
    lookback_days: int = 200,
    min_dollar_vol_m: float = 0.0,
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """
    篩選最新收盤價創 N 日新高的股票。
    回傳：(valid_universe_df, new_high_df)
    """
    records: List[Dict[str, object]] = []
    valid_symbols: List[str] = []

    for row in constituents.itertuples(index=False):
        symbol = row.Symbol
        if symbol not in close_df.columns:
            continue

        s_close = close_df[symbol].dropna()
        if len(s_close) < lookback_days:
            continue

        window_close = s_close.iloc[-lookback_days:]
        latest_date = window_close.index[-1]
        latest_close = float(window_close.iloc[-1])
        prev_close = float(window_close.iloc[-2]) if len(window_close) >= 2 else latest_close
        prev_high = float(window_close.iloc[:-1].max())
        window_max = float(window_close.max())

        # 計算近 20 日平均成交額（百萬美元）
        avg_dollar_vol_m = 0.0
        if symbol in vol_df.columns:
            s_vol = vol_df[symbol].reindex(s_close.index).fillna(0.0)
            dollar_vol = (s_close * s_vol).iloc[-20:]
            avg_dollar_vol_m = float(dollar_vol.mean() / 1e6)

        if avg_dollar_vol_m < min_dollar_vol_m:
            continue

        valid_symbols.append(symbol)

        # 判斷是否創 lookback_days 日收盤新高（加入微小浮點容差）
        if latest_close >= window_max - 1e-9:
            ret_1d_pct = ((latest_close / prev_close) - 1.0) * 100.0 if prev_close > 0 else 0.0
            breakout_pct = ((latest_close / prev_high) - 1.0) * 100.0 if prev_high > 0 else 0.0
            records.append(
                {
                    "Date": pd.Timestamp(latest_date).strftime("%Y-%m-%d"),
                    "Symbol": symbol,
                    "Security": row.Security,
                    "GICS_Sector": getattr(row, "_2", row[2]),
                    "GICS_Sub_Industry": getattr(row, "_3", row[3]),
                    "Close": round(latest_close, 2),
                    "Return_1D_Pct": round(ret_1d_pct, 2),
                    "Breakout_Above_Prev_High_Pct": round(breakout_pct, 2),
                    "Avg_Dollar_Vol_20D_M": round(avg_dollar_vol_m, 1),
                }
            )

    valid_universe = constituents[constituents["Symbol"].isin(valid_symbols)].copy()
    valid_universe = valid_universe.rename(
        columns={"GICS Sector": "GICS_Sector", "GICS Sub-Industry": "GICS_Sub_Industry"}
    )

    if records:
        new_high_df = pd.DataFrame(records).sort_values(
            by=["GICS_Sector", "GICS_Sub_Industry", "Breakout_Above_Prev_High_Pct"],
            ascending=[True, True, False],
        ).reset_index(drop=True)
    else:
        new_high_df = pd.DataFrame(
            columns=[
                "Date",
                "Symbol",
                "Security",
                "GICS_Sector",
                "GICS_Sub_Industry",
                "Close",
                "Return_1D_Pct",
                "Breakout_Above_Prev_High_Pct",
                "Avg_Dollar_Vol_20D_M",
            ]
        )

    return valid_universe, new_high_df


def attach_tw_mapping(new_high_df: pd.DataFrame, tw_map_path: Optional[Path]) -> pd.DataFrame:
    """
    若提供台股對照表 CSV，自動將對應台股族群與個股併入結果。
    建議 CSV 欄位：
      - 依個股對照：Symbol, TW_Theme, TW_Stocks
      - 或依細分行業對照：GICS_Sub_Industry, TW_Theme, TW_Stocks
    """
    if tw_map_path is None or not tw_map_path.exists() or new_high_df.empty:
        return new_high_df

    tw_df = pd.read_csv(tw_map_path)
    result = new_high_df.copy()

    if "Symbol" in tw_df.columns:
        cols = [c for c in ["Symbol", "TW_Theme", "TW_Stocks"] if c in tw_df.columns]
        result = result.merge(tw_df[cols].drop_duplicates("Symbol"), on="Symbol", how="left")
    elif "GICS_Sub_Industry" in tw_df.columns:
        cols = [c for c in ["GICS_Sub_Industry", "TW_Theme", "TW_Stocks"] if c in tw_df.columns]
        result = result.merge(
            tw_df[cols].drop_duplicates("GICS_Sub_Industry"),
            on="GICS_Sub_Industry",
            how="left",
        )
    return result


def build_gics_summary(
    valid_universe: pd.DataFrame,
    new_high_df: pd.DataFrame,
    group_col: str,
    include_sector_col: bool = False,
) -> pd.DataFrame:
    """計算各 GICS 分類的總家數、創高家數、創高比例（%）與創高個股名單。"""
    group_keys = ["GICS_Sector", group_col] if include_sector_col else [group_col]

    totals = (
        valid_universe.groupby(group_keys, as_index=False)["Symbol"]
        .count()
        .rename(columns={"Symbol": "Total_Count"})
    )

    if new_high_df.empty:
        summary = totals.copy()
        summary["New_High_Count"] = 0
        summary["New_High_Ratio_Pct"] = 0.0
        summary["Tickers"] = ""
    else:
        highs = (
            new_high_df.groupby(group_keys, as_index=False)
            .agg(
                New_High_Count=("Symbol", "count"),
                Tickers=("Symbol", lambda s: ", ".join(s.tolist())),
            )
        )
        summary = totals.merge(highs, on=group_keys, how="left")
        summary["New_High_Count"] = summary["New_High_Count"].fillna(0).astype(int)
        summary["Tickers"] = summary["Tickers"].fillna("")
        summary["New_High_Ratio_Pct"] = (
            summary["New_High_Count"] / summary["Total_Count"] * 100.0
        ).round(2)

    summary = summary.sort_values(
        by=["New_High_Ratio_Pct", "New_High_Count", "Total_Count"],
        ascending=[False, False, False],
    ).reset_index(drop=True)
    return summary


def append_history(history_path: Path, trade_date: str, sector_summary: pd.DataFrame) -> None:
    """將每日 GICS 11 大產業創高比例追加至歷史紀錄檔，方便後續追蹤 5 日趨勢。"""
    daily_record = sector_summary[
        ["GICS_Sector", "Total_Count", "New_High_Count", "New_High_Ratio_Pct"]
    ].copy()
    daily_record.insert(0, "Date", trade_date)

    if history_path.exists():
        hist_df = pd.read_csv(history_path)
        hist_df = hist_df[hist_df["Date"] != trade_date]
        combined = pd.concat([hist_df, daily_record], ignore_index=True)
    else:
        combined = daily_record

    combined = combined.sort_values(["Date", "New_High_Ratio_Pct"], ascending=[True, False])
    combined.to_csv(history_path, index=False, encoding="utf-8-sig")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="S&P 500 每日 200 日收盤新高與 GICS 類股強勢度統計"
    )
    parser.add_argument(
        "--lookback",
        type=int,
        default=200,
        help="創高回溯交易日數（預設：200）",
    )
    parser.add_argument(
        "--min-dollar-vol",
        type=float,
        default=0.0,
        help="最低 20 日平均成交額門檻，單位為百萬美元（預設：0，不過濾）",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("./output"),
        help="結果 CSV 輸出資料夾（預設：./output）",
    )
    parser.add_argument(
        "--tw-map",
        type=Path,
        default=None,
        help="選填：台股對照表 CSV 路徑（含 Symbol 或 GICS_Sub_Industry 欄位）",
    )
    parser.add_argument(
        "--refresh-cache",
        action="store_true",
        help="強制重新從維基百科更新 S&P 500 成分股與 GICS 分類快取",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    cache_path = args.output_dir / "sp500_gics_cache.csv"

    # 1. 取得成分股與 GICS 分類
    constituents = fetch_sp500_constituents(
        cache_path=cache_path,
        force_refresh=args.refresh_cache,
    )

    # 2. 下載近一年還原收盤價與成交量（確保涵蓋至少 200 個交易日）
    close_df, vol_df = download_price_history(
        tickers=constituents["Symbol"].tolist(),
        period="1y",
        batch_size=100,
        pause_sec=1.0,
    )

    # 3. 篩選 200 日收盤新高
    valid_universe, new_high_df = screen_n_day_highs(
        constituents=constituents,
        close_df=close_df,
        vol_df=vol_df,
        lookback_days=args.lookback,
        min_dollar_vol_m=args.min_dollar_vol,
    )
    new_high_df = attach_tw_mapping(new_high_df, args.tw_map)

    # 4. 統計 GICS 大分類（11 產業）與細分行業強勢度
    sector_summary = build_gics_summary(
        valid_universe=valid_universe,
        new_high_df=new_high_df,
        group_col="GICS_Sector",
        include_sector_col=False,
    )
    subindustry_summary = build_gics_summary(
        valid_universe=valid_universe,
        new_high_df=new_high_df,
        group_col="GICS_Sub_Industry",
        include_sector_col=True,
    )

    trade_date = (
        str(new_high_df["Date"].iloc[0])
        if not new_high_df.empty
        else pd.Timestamp(close_df.index[-1]).strftime("%Y-%m-%d")
    )

    # 5. 輸出 CSV 與累積歷史紀錄
    daily_dir = args.output_dir / trade_date
    daily_dir.mkdir(parents=True, exist_ok=True)

    new_high_df.to_csv(daily_dir / "new_high_stocks.csv", index=False, encoding="utf-8-sig")
    sector_summary.to_csv(daily_dir / "gics_sector_summary.csv", index=False, encoding="utf-8-sig")
    subindustry_summary.to_csv(
        daily_dir / "gics_subindustry_summary.csv", index=False, encoding="utf-8-sig"
    )
    append_history(args.output_dir / "sector_breadth_history.csv", trade_date, sector_summary)

    # 6. 終端機列印重點摘要
    total_valid = len(valid_universe)
    total_highs = len(new_high_df)
    market_ratio = (total_highs / total_valid * 100.0) if total_valid else 0.0

    print("\n" + "=" * 72)
    print(f"S&P 500 創 {args.lookback} 日收盤新高統計 | 交易日：{trade_date}")
    print(f"有效標的：{total_valid} 檔 | 創高家數：{total_highs} 檔（占比 {market_ratio:.2f}%）")
    print("=" * 72)

    print("\n【GICS 11 大產業強勢排行（依創高比例排序）】")
    print(
        sector_summary[["GICS_Sector", "New_High_Count", "Total_Count", "New_High_Ratio_Pct"]]
        .to_string(index=False)
    )

    print("\n【GICS 細分行業強勢排行 Top 15】")
    top_sub = subindustry_summary[subindustry_summary["New_High_Count"] > 0].head(15)
    if top_sub.empty:
        print("今日無創高個股。")
    else:
        print(
            top_sub[
                [
                    "GICS_Sector",
                    "GICS_Sub_Industry",
                    "New_High_Count",
                    "Total_Count",
                    "New_High_Ratio_Pct",
                    "Tickers",
                ]
            ].to_string(index=False)
        )

    print(f"\n[DONE] 完整報表已輸出至：{daily_dir.resolve()}")


if __name__ == "__main__":
    main()