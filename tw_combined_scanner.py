#!/usr/bin/env python3
"""
台股合併看盤腳本：一次下載全市場價量，同時執行兩大策略並合併推播至 LINE
===========================================================================
【策略一：產業動能＋爆量】
  1. 同一個台股官方產業中，「近 10 個交易日上漲 >= 15%」的股票 > 3 檔（4 檔以上）
  2. 符合 1. 的產業，近 5 日平均成交量 > 近 20 日平均成交量 50% 以上（>= 1.5 倍）

【策略二：均線糾結＋創 200 日新高＋放量突破】
  1. 收盤價 5、10、20、60、120 日均線最大與最小差距 <= 10%
  2. 當日收盤價創近 200 個交易日收盤新高
  3. 近 3 日平均成交量 > 近 20 日平均成交量的 1 倍

安裝必要套件：
    pip install pandas yfinance requests lxml

執行方式：
    python tw_combined_scanner.py
"""

from __future__ import annotations

import argparse
import io
import os
import re
import time
from datetime import datetime, timedelta
from pathlib import Path
from typing import Dict, List, Tuple

import pandas as pd
import requests
import yfinance as yf

TWSE_ISIN_URL = "https://isin.twse.com.tw/isin/C_public.jsp?strMode=2"  # 上市
TPEX_ISIN_URL = "https://isin.twse.com.tw/isin/C_public.jsp?strMode=4"  # 上櫃
LINE_PUSH_URL = "https://api.line.me/v2/bot/message/push"
LINE_BROADCAST_URL = "https://api.line.me/v2/bot/message/broadcast"

HTTP_HEADERS = {
    "User-Agent": (
        "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
        "AppleWebKit/537.36 (KHTML, like Gecko) "
        "Chrome/124.0.0.0 Safari/537.36"
    )
}


def _parse_isin_table(url: str, suffix: str, market_label: str) -> pd.DataFrame:
    """解析證交所 ISIN 頁面，只保留 4 碼普通股與官方產業別。"""
    resp = requests.get(url, headers=HTTP_HEADERS, timeout=30)
    resp.raise_for_status()
    resp.encoding = "big5"

    tables = pd.read_html(io.StringIO(resp.text))
    raw = tables[0].copy()
    raw.columns = raw.iloc[0]
    raw = raw.iloc[1:].reset_index(drop=True)

    rows: List[Dict[str, str]] = []
    for r in raw.itertuples(index=False):
        code_name = str(r[0]).strip()
        industry = str(r[4]).strip() if len(r) > 4 else ""
        m = re.match(r"^(\d{4})[\s\u3000]+(.+)$", code_name)
        if not m or not industry or industry.lower() == "nan":
            continue
        code, name = m.group(1), m.group(2).strip()
        rows.append(
            {
                "Code": code,
                "Name": name,
                "Ticker": f"{code}{suffix}",
                "Market": market_label,
                "Industry": industry,
            }
        )
    return pd.DataFrame(rows)


def fetch_tw_stock_list(
    cache_path: Path,
    market: str = "all",
    cache_days: int = 30,
    force_refresh: bool = False,
) -> pd.DataFrame:
    """取得台股上市／上櫃普通股與官方產業別清單，並快取為本地 CSV。"""
    if (
        not force_refresh
        and cache_path.exists()
        and datetime.fromtimestamp(cache_path.stat().st_mtime)
        >= datetime.now() - timedelta(days=cache_days)
    ):
        print(f"[INFO] 讀取本地快取的台股清單：{cache_path}")
        df = pd.read_csv(cache_path, dtype=str)
    else:
        print("[INFO] 正在從證交所 ISIN 更新台股上市／上櫃普通股與產業別...")
        frames = [_parse_isin_table(TWSE_ISIN_URL, ".TW", "上市")]
        time.sleep(1.0)
        frames.append(_parse_isin_table(TPEX_ISIN_URL, ".TWO", "上櫃"))
        df = pd.concat(frames, ignore_index=True).drop_duplicates("Code").reset_index(drop=True)
        cache_path.parent.mkdir(parents=True, exist_ok=True)
        df.to_csv(cache_path, index=False, encoding="utf-8-sig")
        print(f"[INFO] 已取得 {len(df)} 檔台股普通股並快取至 {cache_path}")

    if market == "twse":
        df = df[df["Market"] == "上市"].reset_index(drop=True)
    elif market == "tpex":
        df = df[df["Market"] == "上櫃"].reset_index(drop=True)
    return df


def download_tw_history(
    tickers: List[str],
    period: str = "1y",
    batch_size: int = 100,
    pause_sec: float = 1.0,
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """一次分批下載近 1 年還原收盤價與成交量，同時供給兩套策略共用。"""
    close_frames: List[pd.DataFrame] = []
    vol_frames: List[pd.DataFrame] = []
    total_batches = (len(tickers) + batch_size - 1) // batch_size

    for idx in range(0, len(tickers), batch_size):
        batch = tickers[idx : idx + batch_size]
        batch_no = idx // batch_size + 1
        print(f"[INFO] 下載台股歷史價量中（第 {batch_no}/{total_batches} 批，共 {len(batch)} 檔）...")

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
            t_name = batch[0]
            close_df = data[["Close"]].rename(columns={"Close": t_name})
            vol_df = data[["Volume"]].rename(columns={"Volume": t_name})

        close_frames.append(close_df)
        vol_frames.append(vol_df)

        if batch_no < total_batches:
            time.sleep(pause_sec)

    if not close_frames:
        raise RuntimeError("無法取得任何台股價量資料，請檢查網路連線或 yfinance 版本。")

    all_close = pd.concat(close_frames, axis=1)
    all_vol = pd.concat(vol_frames, axis=1)
    all_close = all_close.loc[:, ~all_close.columns.duplicated()].sort_index()
    all_vol = all_vol.loc[:, ~all_vol.columns.duplicated()].sort_index()
    return all_close, all_vol


def screen_tw_momentum_industries(
    stock_df: pd.DataFrame,
    close_df: pd.DataFrame,
    vol_df: pd.DataFrame,
    return_days: int = 10,
    min_return_pct: float = 15.0,
    min_surge_stocks: int = 3,
    short_vol_days: int = 5,
    long_vol_days: int = 20,
    min_vol_increase_pct: float = 50.0,
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """策略一：同產業 10 日漲 >= 15% 超過 3 檔，且近 5 日均量 > 近 20 日均量 50% 以上。"""
    min_required_days = max(return_days + 1, long_vol_days)
    industry_rows: List[Dict[str, object]] = []
    stock_rows: List[Dict[str, object]] = []

    for industry_name, grp in stock_df.groupby("Industry"):
        valid_grp = grp[grp["Ticker"].isin(close_df.columns) & grp["Ticker"].isin(vol_df.columns)]
        if valid_grp.empty:
            continue

        tickers = valid_grp["Ticker"].tolist()
        surge_stocks_in_ind: List[Dict[str, object]] = []

        for r in valid_grp.itertuples(index=False):
            s_close = close_df[r.Ticker].dropna()
            s_vol = vol_df[r.Ticker].reindex(s_close.index).fillna(0.0)
            if len(s_close) < min_required_days:
                continue

            latest_close = float(s_close.iloc[-1])
            base_close = float(s_close.iloc[-(return_days + 1)])
            if base_close <= 0:
                continue

            ret_pct = ((latest_close / base_close) - 1.0) * 100.0
            if ret_pct >= min_return_pct:
                v5 = float(s_vol.iloc[-short_vol_days:].mean())
                v20 = float(s_vol.iloc[-long_vol_days:].mean())
                stock_vol_inc = ((v5 / v20) - 1.0) * 100.0 if v20 > 0 else 0.0
                surge_stocks_in_ind.append(
                    {
                        "Date": pd.Timestamp(s_close.index[-1]).strftime("%Y-%m-%d"),
                        "Industry": industry_name,
                        "Code": r.Code,
                        "Name": r.Name,
                        "Market": r.Market,
                        "Close": round(latest_close, 2),
                        "Return_10D_Pct": round(ret_pct, 2),
                        "Stock_Vol_5D_vs_20D_Pct": round(stock_vol_inc, 1),
                    }
                )

        ind_daily_vol = vol_df[tickers].fillna(0.0).sum(axis=1)
        ind_daily_vol = ind_daily_vol[ind_daily_vol > 0]
        if len(ind_daily_vol) < long_vol_days:
            continue

        avg_vol_short = float(ind_daily_vol.iloc[-short_vol_days:].mean())
        avg_vol_long = float(ind_daily_vol.iloc[-long_vol_days:].mean())
        vol_increase_pct = ((avg_vol_short / avg_vol_long) - 1.0) * 100.0 if avg_vol_long > 0 else 0.0

        surge_stocks_in_ind.sort(key=lambda x: x["Return_10D_Pct"], reverse=True)
        surge_count = len(surge_stocks_in_ind)
        passed = (surge_count > min_surge_stocks) and (vol_increase_pct >= min_vol_increase_pct)

        top_labels = ", ".join(
            f"{s['Code']} {s['Name']}(+{s['Return_10D_Pct']:.1f}%)" for s in surge_stocks_in_ind[:6]
        )

        industry_rows.append(
            {
                "Industry": industry_name,
                "Total_Count": len(tickers),
                "Surge_Stock_Count": surge_count,
                "Vol_5D_vs_20D_Pct": round(vol_increase_pct, 2),
                "Passed": passed,
                "Top_Surge_Stocks": top_labels,
            }
        )

        if passed:
            stock_rows.extend(surge_stocks_in_ind)

    ind_cols = ["Industry", "Total_Count", "Surge_Stock_Count", "Vol_5D_vs_20D_Pct", "Passed", "Top_Surge_Stocks"]
    stk_cols = ["Date", "Industry", "Code", "Name", "Market", "Close", "Return_10D_Pct", "Stock_Vol_5D_vs_20D_Pct"]

    all_stats_df = pd.DataFrame(industry_rows) if industry_rows else pd.DataFrame(columns=ind_cols)
    if not all_stats_df.empty:
        all_stats_df = all_stats_df.sort_values(
            by=["Passed", "Surge_Stock_Count", "Vol_5D_vs_20D_Pct"],
            ascending=[False, False, False],
        ).reset_index(drop=True)

    qualified_ind_df = (
        all_stats_df[all_stats_df["Passed"]].drop(columns=["Passed"]).reset_index(drop=True)
        if not all_stats_df.empty
        else pd.DataFrame(columns=[c for c in ind_cols if c != "Passed"])
    )
    qualified_stk_df = (
        pd.DataFrame(stock_rows).sort_values(["Industry", "Return_10D_Pct"], ascending=[True, False]).reset_index(drop=True)
        if stock_rows
        else pd.DataFrame(columns=stk_cols)
    )
    return qualified_ind_df, qualified_stk_df, all_stats_df


def screen_ma_squeeze_200d_breakout(
    stock_df: pd.DataFrame,
    close_df: pd.DataFrame,
    vol_df: pd.DataFrame,
    ma_windows: Tuple[int, ...] = (5, 10, 20, 60, 120),
    max_ma_spread_pct: float = 10.0,
    high_lookback_days: int = 200,
    short_vol_days: int = 3,
    long_vol_days: int = 20,
    min_vol_ratio: float = 1.0,
    min_avg_vol_lots: float = 0.0,
) -> pd.DataFrame:
    """策略二：5/10/20/60/120 均線差距 <= 10%、創 200 日新高、近 3 日均量 > 近 20 日均量 1 倍。"""
    min_required = max(max(ma_windows), high_lookback_days, long_vol_days)
    records: List[Dict[str, object]] = []

    for r in stock_df.itertuples(index=False):
        ticker = r.Ticker
        if ticker not in close_df.columns or ticker not in vol_df.columns:
            continue

        s_close = close_df[ticker].dropna()
        if len(s_close) < min_required:
            continue

        s_vol = vol_df[ticker].reindex(s_close.index).fillna(0.0)
        latest_date = pd.Timestamp(s_close.index[-1]).strftime("%Y-%m-%d")
        latest_close = float(s_close.iloc[-1])

        # 條件 2：創 200 日收盤新高
        max_200d = float(s_close.iloc[-high_lookback_days:].max())
        if latest_close < max_200d - 1e-9:
            continue

        # 條件 1：5/10/20/60/120 均線差距 <= 10%
        ma_vals = [float(s_close.iloc[-w:].mean()) for w in ma_windows]
        ma_min, ma_max = min(ma_vals), max(ma_vals)
        if ma_min <= 0:
            continue
        ma_spread_pct = ((ma_max - ma_min) / ma_min) * 100.0
        if ma_spread_pct > max_ma_spread_pct:
            continue

        # 條件 3：近 3 日均量 > 近 20 日均量 1 倍
        avg_vol_3d = float(s_vol.iloc[-short_vol_days:].mean())
        avg_vol_20d = float(s_vol.iloc[-long_vol_days:].mean())
        if avg_vol_20d <= 0:
            continue
        avg_vol_3d_lots = avg_vol_3d / 1000.0
        avg_vol_20d_lots = avg_vol_20d / 1000.0
        if avg_vol_20d_lots < min_avg_vol_lots:
            continue

        vol_ratio = avg_vol_3d / avg_vol_20d
        if vol_ratio <= min_vol_ratio:
            continue

        prev_close = float(s_close.iloc[-2]) if len(s_close) >= 2 else latest_close
        ret_1d_pct = ((latest_close / prev_close) - 1.0) * 100.0 if prev_close > 0 else 0.0

        records.append(
            {
                "Date": latest_date,
                "Code": r.Code,
                "Name": r.Name,
                "Market": r.Market,
                "Industry": r.Industry,
                "Close": round(latest_close, 2),
                "Return_1D_Pct": round(ret_1d_pct, 2),
                "MA_Spread_Pct": round(ma_spread_pct, 2),
                "Vol_3D_vs_20D_Ratio": round(vol_ratio, 2),
                "Avg_Vol_3D_Lots": round(avg_vol_3d_lots, 1),
                "Avg_Vol_20D_Lots": round(avg_vol_20d_lots, 1),
            }
        )

    cols = [
        "Date", "Code", "Name", "Market", "Industry", "Close",
        "Return_1D_Pct", "MA_Spread_Pct", "Vol_3D_vs_20D_Ratio",
        "Avg_Vol_3D_Lots", "Avg_Vol_20D_Lots",
    ]
    if not records:
        return pd.DataFrame(columns=cols)

    return (
        pd.DataFrame(records)
        .sort_values(by=["Vol_3D_vs_20D_Ratio", "MA_Spread_Pct"], ascending=[False, True])
        .reset_index(drop=True)
    )


def build_combined_line_message(
    trade_date: str,
    qualified_ind_df: pd.DataFrame,
    all_stats_df: pd.DataFrame,
    ma_squeeze_df: pd.DataFrame,
    max_ma_items: int = 15,
) -> str:
    """將兩大台股策略合併成一則易讀的 LINE 盤後快報（自動控管於 5,000 字內）。"""
    lines: List[str] = [
        f"🇹🇼 台股盤後雙策略快報（{trade_date}）",
        "━━━━━━━━━━━━━━━━",
        "【策略一】產業動能＋爆量",
        "（10日漲≥15% >3檔 且 5日均量>20日均量+50%）",
    ]

    if qualified_ind_df.empty:
        lines.append("• 今日無同時達標之爆量飆漲產業。")
        watch = all_stats_df[all_stats_df["Surge_Stock_Count"] > 0].head(3)
        if not watch.empty:
            lines.append("👀 觀察前 3 產業：")
            for idx, r in enumerate(watch.itertuples(index=False), start=1):
                lines.append(
                    f"  {idx}. {r.Industry}：{r.Surge_Stock_Count} 檔漲≥15%｜5/20量比 {r.Vol_5D_vs_20D_Pct:+.1f}%"
                )
    else:
        lines.append(f"🔥 達標產業（共 {len(qualified_ind_df)} 個）：")
        for idx, r in enumerate(qualified_ind_df.head(6).itertuples(index=False), start=1):
            lines.append(
                f"{idx}. {r.Industry}（{r.Surge_Stock_Count}/{r.Total_Count} 檔｜量增 +{r.Vol_5D_vs_20D_Pct:.1f}%）\n"
                f"   領漲：{r.Top_Surge_Stocks}"
            )

    lines.extend(
        [
            "",
            "━━━━━━━━━━━━━━━━",
            "【策略二】均線糾結＋200日新高突破",
            "（5/10/20/60/120均線差≤10%｜創200日高｜3日均量>20日均量1倍）",
            f"🎯 達標家數：{len(ma_squeeze_df)} 檔",
        ]
    )

    if ma_squeeze_df.empty:
        lines.append("• 今日無符合條件的台股。")
    else:
        for r in ma_squeeze_df.head(max_ma_items).itertuples(index=False):
            lines.append(
                f"• {r.Code} {r.Name}（{r.Industry}）\n"
                f"  收 {r.Close:g} ({r.Return_1D_Pct:+.1f}%)｜均線差 {r.MA_Spread_Pct:.1f}%｜量比 {r.Vol_3D_vs_20D_Ratio:.2f}x（3日均 {r.Avg_Vol_3D_Lots:.0f} 張）"
            )
        if len(ma_squeeze_df) > max_ma_items:
            lines.append(f"…其餘 {len(ma_squeeze_df) - max_ma_items} 檔請見 GitHub output/tw_combined/{trade_date}/")

    msg = "\n".join(lines)
    if len(msg) > 4800:
        msg = msg[:4780] + "\n…（訊息過長已截斷，完整明細請見 GitHub CSV）"
    return msg


def send_line_message(text: str) -> None:
    """沿用 LINE Messaging API 推播至手機。"""
    token = os.environ.get("LINE_CHANNEL_ACCESS_TOKEN", "").strip()
    user_id = os.environ.get("LINE_USER_ID", "").strip()
    if not token:
        print("[INFO] 未偵測到 LINE_CHANNEL_ACCESS_TOKEN，略過 LINE 推播。")
        return

    headers = {
        "Authorization": f"Bearer {token}",
        "Content-Type": "application/json",
    }
    messages = [{"type": "text", "text": text}]
    if user_id:
        url, payload, mode = LINE_PUSH_URL, {"to": user_id, "messages": messages}, "Push"
    else:
        url, payload, mode = LINE_BROADCAST_URL, {"messages": messages}, "Broadcast"

    try:
        resp = requests.post(url, headers=headers, json=payload, timeout=20)
        resp.raise_for_status()
        print(f"[INFO] LINE 推播成功（模式：{mode}）！")
    except Exception as exc:
        print(f"[WARN] LINE 推播失敗：{exc}")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="台股盤後雙策略合併掃描器（產業爆量＋均線糾結創高）")
    parser.add_argument("--market", choices=["all", "twse", "tpex"], default="all", help="掃描市場（預設：all 上市＋上櫃）")
    parser.add_argument("--min-vol-ratio", type=float, default=1.0, help="策略二：近 3 日均量須大於近 20 日均量倍數（預設：1.0）")
    parser.add_argument("--min-avg-vol-lots", type=float, default=0.0, help="策略二：最低 20 日均量門檻（張），預設 0")
    parser.add_argument("--output-dir", type=Path, default=Path("./output/tw_combined"), help="報表輸出資料夾")
    parser.add_argument("--no-line", action="store_true", help="停用 LINE 推播")
    parser.add_argument("--refresh-cache", action="store_true", help="強制更新台股清單快取")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    cache_path = args.output_dir / "tw_industry_cache.csv"

    # 1. 取得清單並一次下載全市場近 1 年日線資料
    stock_df = fetch_tw_stock_list(
        cache_path=cache_path,
        market=args.market,
        force_refresh=args.refresh_cache,
    )
    close_df, vol_df = download_tw_history(
        tickers=stock_df["Ticker"].tolist(),
        period="1y",
        batch_size=100,
        pause_sec=1.0,
    )

    # 2. 執行策略一（產業動能＋爆量）
    qualified_ind_df, qualified_stk_df, all_stats_df = screen_tw_momentum_industries(
        stock_df=stock_df,
        close_df=close_df,
        vol_df=vol_df,
        return_days=10,
        min_return_pct=15.0,
        min_surge_stocks=3,
        short_vol_days=5,
        long_vol_days=20,
        min_vol_increase_pct=50.0,
    )

    # 3. 執行策略二（均線糾結＋200日新高＋放量）
    ma_squeeze_df = screen_ma_squeeze_200d_breakout(
        stock_df=stock_df,
        close_df=close_df,
        vol_df=vol_df,
        max_ma_spread_pct=10.0,
        high_lookback_days=200,
        min_vol_ratio=args.min_vol_ratio,
        min_avg_vol_lots=args.min_avg_vol_lots,
    )

    trade_date = pd.Timestamp(close_df.index[-1]).strftime("%Y-%m-%d")
    daily_dir = args.output_dir / trade_date
    daily_dir.mkdir(parents=True, exist_ok=True)

    # 4. 儲存報表
    qualified_ind_df.to_csv(daily_dir / "tw_momentum_industries.csv", index=False, encoding="utf-8-sig")
    qualified_stk_df.to_csv(daily_dir / "tw_surge_stocks.csv", index=False, encoding="utf-8-sig")
    ma_squeeze_df.to_csv(daily_dir / "tw_ma_squeeze_200d.csv", index=False, encoding="utf-8-sig")

    # 5. 終端機列印與合併推播至 LINE
    msg = build_combined_line_message(
        trade_date=trade_date,
        qualified_ind_df=qualified_ind_df,
        all_stats_df=all_stats_df,
        ma_squeeze_df=ma_squeeze_df,
    )
    print("\n" + msg + "\n")

    if not args.no_line:
        send_line_message(msg)

    print(f"[DONE] 雙策略報表已輸出至：{daily_dir.resolve()}")


if __name__ == "__main__":
    main()