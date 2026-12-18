#!/usr/bin/env python3
"""
台股獨立策略：均線糾結（5/10/20/60/120）＋創 200 日新高＋近 3 日放量突破
=========================================================================
篩選條件（同時滿足）：
1. 收盤價之 5、10、20、60、120 日均線糾結，最大與最小均線差距 <= 10%
   公式：(max(MA5..MA120) - min(MA5..MA120)) / min(MA5..MA120) <= 10%
2. 最新交易日收盤價創近 200 個交易日收盤新高
3. 近 3 日平均成交量 > 近 20 日平均成交量的 1 倍（可透過 --min-vol-ratio 調整倍數）

安裝必要套件：
    pip install pandas yfinance requests lxml

執行方式：
    python tw_ma_squeeze_200d_scanner.py
    python tw_ma_squeeze_200d_scanner.py --max-ma-spread 10 --lookback 200 --min-vol-ratio 1.0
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
    """取得台股上市／上櫃普通股清單，並快取為本地 CSV。"""
    if (
        not force_refresh
        and cache_path.exists()
        and datetime.fromtimestamp(cache_path.stat().st_mtime)
        >= datetime.now() - timedelta(days=cache_days)
    ):
        print(f"[INFO] 讀取本地快取的台股清單：{cache_path}")
        df = pd.read_csv(cache_path, dtype=str)
    else:
        print("[INFO] 正在從證交所 ISIN 更新台股上市／上櫃普通股清單...")
        frames = [
            _parse_isin_table(TWSE_ISIN_URL, ".TW", "上市"),
        ]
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
    """分批下載台股近 1 年還原收盤價與成交量（確保涵蓋至少 200 個交易日）。"""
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
    """
    篩選同時符合三大條件的台股：
      1. 5、10、20、60、120 日均線最大與最小差距 <= max_ma_spread_pct（預設 10%）
      2. 當日收盤價創近 200 日收盤新高
      3. 近 3 日平均成交量 > 近 20 日平均成交量的 min_vol_ratio 倍（預設 > 1.0 倍）
    """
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

        # 條件 2：當日收盤價創近 200 日收盤新高
        max_200d = float(s_close.iloc[-high_lookback_days:].max())
        if latest_close < max_200d - 1e-9:
            continue

        # 條件 1：5、10、20、60、120 日均線差距在 10% 以內
        ma_vals = [float(s_close.iloc[-w:].mean()) for w in ma_windows]
        ma_min = min(ma_vals)
        ma_max = max(ma_vals)
        if ma_min <= 0:
            continue
        ma_spread_pct = ((ma_max - ma_min) / ma_min) * 100.0
        if ma_spread_pct > max_ma_spread_pct:
            continue

        # 條件 3：近 3 日平均成交量 > 近 20 日平均成交量的 min_vol_ratio 倍
        avg_vol_3d = float(s_vol.iloc[-short_vol_days:].mean())
        avg_vol_20d = float(s_vol.iloc[-long_vol_days:].mean())
        if avg_vol_20d <= 0:
            continue
        # 台股 yfinance Volume 單位為股，除以 1000 換算為張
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
        "Date",
        "Code",
        "Name",
        "Market",
        "Industry",
        "Close",
        "Return_1D_Pct",
        "MA_Spread_Pct",
        "Vol_3D_vs_20D_Ratio",
        "Avg_Vol_3D_Lots",
        "Avg_Vol_20D_Lots",
    ]
    if not records:
        return pd.DataFrame(columns=cols)

    return (
        pd.DataFrame(records)
        .sort_values(by=["Vol_3D_vs_20D_Ratio", "MA_Spread_Pct"], ascending=[False, True])
        .reset_index(drop=True)
    )


def build_line_message(
    trade_date: str,
    result_df: pd.DataFrame,
    max_ma_spread_pct: float,
    high_lookback_days: int,
    min_vol_ratio: float,
    max_items: int = 20,
) -> str:
    """組合台股均線糾結突破策略 LINE 快報。"""
    lines: List[str] = [
        "🎯 台股均線糾結＋200日新高突破快報",
        f"交易日：{trade_date}",
        f"條件：5/10/20/60/120均線差≤{max_ma_spread_pct:.0f}%｜創{high_lookback_days}日新高｜3日均量>{min_vol_ratio:g}倍20日均量",
        f"達標家數：{len(result_df)} 檔",
    ]

    if result_df.empty:
        lines.append("\n今日無符合條件的台股。")
    else:
        lines.append(f"\n🚀 達標名單（依量比排序，顯示前 {min(len(result_df), max_items)} 檔）")
        for r in result_df.head(max_items).itertuples(index=False):
            lines.append(
                f"• {r.Code} {r.Name}（{r.Industry}）\n"
                f"  收 {r.Close:g} ({r.Return_1D_Pct:+.1f}%)｜均線差 {r.MA_Spread_Pct:.1f}%｜量比 {r.Vol_3D_vs_20D_Ratio:.2f}x（3日均 {r.Avg_Vol_3D_Lots:.0f} 張）"
            )
        if len(result_df) > max_items:
            lines.append(f"\n…其餘 {len(result_df) - max_items} 檔請至 GitHub output/tw_ma_squeeze/{trade_date}/ 查看。")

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
    parser = argparse.ArgumentParser(description="台股均線糾結＋200日新高＋放量突破獨立策略")
    parser.add_argument("--market", choices=["all", "twse", "tpex"], default="all", help="掃描市場（預設：all 上市＋上櫃）")
    parser.add_argument("--max-ma-spread", type=float, default=10.0, help="5/10/20/60/120 均線最大差距上限 %（預設：10.0）")
    parser.add_argument("--lookback", type=int, default=200, help="創收盤新高回溯交易日數（預設：200）")
    parser.add_argument("--min-vol-ratio", type=float, default=1.0, help="近 3 日均量須大於近 20 日均量之倍數（預設：1.0）")
    parser.add_argument("--min-avg-vol-lots", type=float, default=0.0, help="最低 20 日均量門檻（張），預設 0 不過濾")
    parser.add_argument("--output-dir", type=Path, default=Path("./output/tw_ma_squeeze"), help="報表輸出資料夾")
    parser.add_argument("--no-line", action="store_true", help="停用 LINE 推播")
    parser.add_argument("--refresh-cache", action="store_true", help="強制更新台股清單快取")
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
        period="1y",
        batch_size=100,
        pause_sec=1.0,
    )

    result_df = screen_ma_squeeze_200d_breakout(
        stock_df=stock_df,
        close_df=close_df,
        vol_df=vol_df,
        max_ma_spread_pct=args.max_ma_spread,
        high_lookback_days=args.lookback,
        min_vol_ratio=args.min_vol_ratio,
        min_avg_vol_lots=args.min_avg_vol_lots,
    )

    trade_date = (
        str(result_df["Date"].iloc[0])
        if not result_df.empty
        else pd.Timestamp(close_df.index[-1]).strftime("%Y-%m-%d")
    )
    daily_dir = args.output_dir / trade_date
    daily_dir.mkdir(parents=True, exist_ok=True)
    result_df.to_csv(daily_dir / "tw_ma_squeeze_200d.csv", index=False, encoding="utf-8-sig")

    print("\n" + "=" * 72)
    print(f"台股均線糾結＋{args.lookback}日新高突破 | 交易日：{trade_date} | 達標：{len(result_df)} 檔")
    print("=" * 72)
    if result_df.empty:
        print("今日無符合條件的台股。")
    else:
        print(result_df.to_string(index=False))

    if not args.no_line:
        msg = build_line_message(
            trade_date=trade_date,
            result_df=result_df,
            max_ma_spread_pct=args.max_ma_spread,
            high_lookback_days=args.lookback,
            min_vol_ratio=args.min_vol_ratio,
        )
        send_line_message(msg)

    print(f"\n[DONE] 報表已輸出至：{daily_dir.resolve()}")


if __name__ == "__main__":
    main()