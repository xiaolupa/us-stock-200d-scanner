#!/usr/bin/env python3
"""
台股（上市＋上櫃）每日產業動能與爆量篩選腳本
=============================================
篩選條件：
1. 掃描同一個台股官方產業中，「近 10 個交易日上漲 >= 15%」的股票家數 > 3 檔（4 檔以上）。
2. 符合條件 1 的產業，該產業近 5 日平均成交量 > 近 20 日平均成交量達 50% 以上（>= 1.5 倍）。

功能：
- 自動從證交所 ISIN 官方頁面抓取並快取上市（.TW）與上櫃（.TWO）普通股及官方「產業別」。
- 透過 yfinance 分批下載近 3 個月還原收盤價與成交量。
- 輸出每日達標產業與個股明細 CSV，並可透過既有 LINE Messaging API 推播至手機。

安裝必要套件：
    pip install pandas yfinance requests lxml

執行方式：
    python tw_industry_momentum_scanner.py
    python tw_industry_momentum_scanner.py --market twse --min-return 15 --min-stocks 3 --min-vol-inc 50
"""

from __future__ import annotations

import argparse
import io
import os
import re
import time
from datetime import datetime, timedelta
from pathlib import Path
from typing import Dict, List, Optional, Tuple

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
        # 只取 4 碼數字普通股（排除權證、ETF、特別股、可轉債）且有產業別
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
        print(f"[INFO] 讀取本地快取的台股產業清單：{cache_path}")
        df = pd.read_csv(cache_path, dtype=str)
    else:
        print("[INFO] 正在從證交所 ISIN 更新台股上市／上櫃普通股與產業別...")
        frames: List[pd.DataFrame] = []
        frames.append(_parse_isin_table(TWSE_ISIN_URL, ".TW", "上市"))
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
    period: str = "3mo",
    batch_size: int = 100,
    pause_sec: float = 1.0,
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """分批下載台股近 3 個月還原收盤價與成交量。"""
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
    """
    篩選台股動能＋爆量產業：
      1. 同產業中，「近 return_days 個交易日漲幅 >= min_return_pct%」的股票家數 > min_surge_stocks（預設 > 3 檔）
      2. 符合 1. 的產業，近 short_vol_days 日平均成交量 > 近 long_vol_days 日平均成交量達 min_vol_increase_pct% 以上（預設 50%+）

    回傳：(qualified_industries_df, qualified_stocks_df, all_industries_stats_df)
    """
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

        # 計算該產業每日總成交量，比較近 5 日均量 vs 近 20 日均量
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
            f"{s['Code']} {s['Name']}(+{s['Return_10D_Pct']:.1f}%)" for s in surge_stocks_in_ind[:8]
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

    all_stats_df = pd.DataFrame(industry_rows)
    if all_stats_df.empty:
        empty_ind = pd.DataFrame(
            columns=["Industry", "Total_Count", "Surge_Stock_Count", "Vol_5D_vs_20D_Pct", "Passed", "Top_Surge_Stocks"]
        )
        empty_stk = pd.DataFrame(
            columns=["Date", "Industry", "Code", "Name", "Market", "Close", "Return_10D_Pct", "Stock_Vol_5D_vs_20D_Pct"]
        )
        return empty_ind, empty_stk, empty_ind

    all_stats_df = all_stats_df.sort_values(
        by=["Passed", "Surge_Stock_Count", "Vol_5D_vs_20D_Pct"],
        ascending=[False, False, False],
    ).reset_index(drop=True)

    qualified_ind_df = all_stats_df[all_stats_df["Passed"]].drop(columns=["Passed"]).reset_index(drop=True)
    qualified_stk_df = (
        pd.DataFrame(stock_rows).sort_values(["Industry", "Return_10D_Pct"], ascending=[True, False]).reset_index(drop=True)
        if stock_rows
        else pd.DataFrame(
            columns=["Date", "Industry", "Code", "Name", "Market", "Close", "Return_10D_Pct", "Stock_Vol_5D_vs_20D_Pct"]
        )
    )
    return qualified_ind_df, qualified_stk_df, all_stats_df


def build_line_message(
    trade_date: str,
    qualified_ind_df: pd.DataFrame,
    all_stats_df: pd.DataFrame,
    return_days: int,
    min_return_pct: float,
    min_surge_stocks: int,
    short_vol_days: int,
    long_vol_days: int,
    min_vol_increase_pct: float,
) -> str:
    """組合台股盤後動能＋爆量產業 LINE 快報。"""
    lines: List[str] = [
        "🇹🇼 台股產業動能＋爆量掃描快報",
        f"交易日：{trade_date}",
        f"條件：{return_days}日漲≥{min_return_pct:.0f}%({min_surge_stocks + 1}檔以上) 且 {short_vol_days}日均量>{long_vol_days}日均量+{min_vol_increase_pct:.0f}%",
    ]

    if qualified_ind_df.empty:
        lines.append("\n⚡ 今日無同時符合兩項條件的爆量飆漲產業。")
        # 附上最接近達標的前 3 個產業作為盤後觀察
        watch = all_stats_df[all_stats_df["Surge_Stock_Count"] > 0].head(3)
        if not watch.empty:
            lines.append("\n👀 盤後觀察（飆漲家數前 3 產業）")
            for idx, r in enumerate(watch.itertuples(index=False), start=1):
                lines.append(
                    f"{idx}. {r.Industry}：{r.Surge_Stock_Count} 檔漲≥{min_return_pct:.0f}%｜5/20日量比 {r.Vol_5D_vs_20D_Pct:+.1f}%"
                )
    else:
        lines.append(f"\n🔥 達標爆量飆漲產業（共 {len(qualified_ind_df)} 個）")
        for idx, r in enumerate(qualified_ind_df.head(8).itertuples(index=False), start=1):
            lines.append(
                f"{idx}. {r.Industry}：{r.Surge_Stock_Count}/{r.Total_Count} 檔達標｜量增 +{r.Vol_5D_vs_20D_Pct:.1f}%\n"
                f"   領漲：{r.Top_Surge_Stocks}"
            )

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
    parser = argparse.ArgumentParser(description="台股每日產業動能與爆量篩選")
    parser.add_argument("--market", choices=["all", "twse", "tpex"], default="all", help="掃描市場（預設：all 上市＋上櫃）")
    parser.add_argument("--return-days", type=int, default=10, help="漲幅回溯交易日數（預設：10）")
    parser.add_argument("--min-return", type=float, default=15.0, help="最低漲幅門檻 %（預設：15.0）")
    parser.add_argument("--min-stocks", type=int, default=3, help="同產業需嚴格大於幾檔（預設：3，即 4 檔以上）")
    parser.add_argument("--short-vol-days", type=int, default=5, help="短天期均量日數（預設：5）")
    parser.add_argument("--long-vol-days", type=int, default=20, help="長天期均量日數（預設：20）")
    parser.add_argument("--min-vol-inc", type=float, default=50.0, help="短均量大於長均量最低百分比 %（預設：50.0）")
    parser.add_argument("--output-dir", type=Path, default=Path("./output/tw_momentum"), help="報表輸出資料夾")
    parser.add_argument("--no-line", action="store_true", help="停用 LINE 推播")
    parser.add_argument("--refresh-cache", action="store_true", help="強制更新台股產業清單快取")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    cache_path = args.output_dir / "tw_industry_cache.csv"

    stock_df = fetch_tw_stock_list(
        cache_path=cache_path,
        market=args.market,
        force_refresh=args.refresh_cache,
    )
    close_df, vol_df = download_tw_history(
        tickers=stock_df["Ticker"].tolist(),
        period="3mo",
        batch_size=100,
        pause_sec=1.0,
    )

    qualified_ind_df, qualified_stk_df, all_stats_df = screen_tw_momentum_industries(
        stock_df=stock_df,
        close_df=close_df,
        vol_df=vol_df,
        return_days=args.return_days,
        min_return_pct=args.min_return,
        min_surge_stocks=args.min_stocks,
        short_vol_days=args.short_vol_days,
        long_vol_days=args.long_vol_days,
        min_vol_increase_pct=args.min_vol_inc,
    )

    trade_date = pd.Timestamp(close_df.index[-1]).strftime("%Y-%m-%d")
    daily_dir = args.output_dir / trade_date
    daily_dir.mkdir(parents=True, exist_ok=True)

    qualified_ind_df.to_csv(daily_dir / "tw_momentum_industries.csv", index=False, encoding="utf-8-sig")
    qualified_stk_df.to_csv(daily_dir / "tw_surge_stocks.csv", index=False, encoding="utf-8-sig")
    all_stats_df.to_csv(daily_dir / "tw_all_industry_stats.csv", index=False, encoding="utf-8-sig")

    print("\n" + "=" * 72)
    print(f"台股產業動能＋爆量掃描 | 交易日：{trade_date} | 達標產業：{len(qualified_ind_df)} 個")
    print("=" * 72)
    if qualified_ind_df.empty:
        print("今日無同時符合兩項條件的爆量飆漲產業。")
    else:
        print(qualified_ind_df.to_string(index=False))

    if not args.no_line:
        msg = build_line_message(
            trade_date=trade_date,
            qualified_ind_df=qualified_ind_df,
            all_stats_df=all_stats_df,
            return_days=args.return_days,
            min_return_pct=args.min_return,
            min_surge_stocks=args.min_stocks,
            short_vol_days=args.short_vol_days,
            long_vol_days=args.long_vol_days,
            min_vol_increase_pct=args.min_vol_inc,
        )
        send_line_message(msg)

    print(f"\n[DONE] 報表已輸出至：{daily_dir.resolve()}")


if __name__ == "__main__":
    main()