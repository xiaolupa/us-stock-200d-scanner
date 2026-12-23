#!/usr/bin/env python3
"""
S&P 500 每日 200 日收盤新高篩選、GICS 類股強勢度統計與台股供應鏈對照腳本
=========================================================================
功能：
1. 自動抓取（並快取）S&P 500 成分股與 GICS 11 大產業／細分行業分類。
2. 透過 yfinance 分批下載近一年還原收盤價（Adjusted Close）與成交量。
3. 篩選出最新交易日收盤價創 200 個交易日新高的個股。
4. 統計 GICS 大分類（Sector）與細分行業（Sub-Industry）的創高家數與創高比例（Breadth %）。
5. 採三層架構對照台股供應鏈與概念股：
   - 第一層：tw_mapping.csv 內人工維護的核心美股（Symbol）
   - 第二層：output/tw_ai_cache.csv 快取；若未收錄且有設定 GEMINI_API_KEY，自動呼叫 Gemini API 批次補全並寫入快取
   - 第三層：tw_mapping.csv 內的 GICS 細分行業（GICS_Sub_Industry）保底對照

安裝必要套件：
    pip install pandas yfinance requests lxml

執行方式：
    python sp500_200d_high_scanner.py --tw-map tw_mapping.csv
    GEMINI_API_KEY=你的金鑰 python sp500_200d_high_scanner.py --tw-map tw_mapping.csv
"""

from __future__ import annotations

import argparse
import io
import json
import os
import time
from datetime import datetime, timedelta
from pathlib import Path
from typing import Dict, List, Optional, Tuple
from zoneinfo import ZoneInfo
import sys

import pandas as pd
import requests
import yfinance as yf

WIKI_SP500_URL = "https://en.wikipedia.org/wiki/List_of_S%26P_500_companies"
GEMINI_API_BASE = "https://generativelanguage.googleapis.com/v1beta/models"
LINE_PUSH_URL = "https://api.line.me/v2/bot/message/push"
LINE_BROADCAST_URL = "https://api.line.me/v2/bot/message/broadcast"
HTTP_HEADERS = {
    "User-Agent": (
        "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
        "AppleWebKit/537.36 (KHTML, like Gecko) "
        "Chrome/124.0.0.0 Safari/537.36"
    )
}


# ---------------------------------------------------------------------------
# 交易日檢查：避免 Yahoo 還沒更新時，把前一天的資料當成今天發出去
# ---------------------------------------------------------------------------
NY_TZ = ZoneInfo("America/New_York")
# 紐約證交所全天休市日（提早收盤日照常交易，不列入）
NYSE_HOLIDAYS = {
    # 2026
    "2026-01-01", "2026-01-19", "2026-02-16", "2026-04-03", "2026-05-25",
    "2026-06-19", "2026-07-03", "2026-09-07", "2026-11-26", "2026-12-25",
    # 2027
    "2027-01-01", "2027-01-18", "2027-02-15", "2027-03-26", "2027-05-31",
    "2027-06-18", "2027-07-05", "2027-09-06", "2027-11-25", "2027-12-24",
}
# 美東收盤 16:00 後再等一段時間，Yahoo 才會有完整日線
DATA_READY_HOUR_ET = 18


def is_us_trading_day(d: pd.Timestamp) -> bool:
    return d.weekday() < 5 and d.strftime("%Y-%m-%d") not in NYSE_HOLIDAYS


def expected_us_session(now: Optional[datetime] = None) -> str:
    """依現在的紐約時間，推算「應該已經有收盤資料」的最近一個美股交易日。"""
    now_et = (now or datetime.now(tz=NY_TZ)).astimezone(NY_TZ)
    if str(now_et.year) not in {h[:4] for h in NYSE_HOLIDAYS}:
        print(f"[WARN] NYSE_HOLIDAYS 沒有 {now_et.year} 年的休市日，請補上")
    d = pd.Timestamp(now_et.date())
    if now_et.hour < DATA_READY_HOUR_ET:
        d -= pd.Timedelta(days=1)
    while not is_us_trading_day(d):
        d -= pd.Timedelta(days=1)
    return d.strftime("%Y-%m-%d")


def resolve_trade_date(close_df: pd.DataFrame, min_coverage: float = 0.9) -> Optional[str]:
    """
    以「所有成分股」判斷資料的最新交易日：
    取最近一個有至少 min_coverage 比例股票有收盤價的日期，
    不再用單一股票自己 dropna 後的最後一天。
    """
    if close_df.empty:
        return None
    coverage = close_df.notna().mean(axis=1)
    good = coverage[coverage >= min_coverage]
    if good.empty:
        return None
    return pd.Timestamp(good.index.max()).strftime("%Y-%m-%d")


# ---------------------------------------------------------------------------
# 備援資料來源：Massive（原 Polygon.io）Daily Market Summary
# 一次請求取得全美股某一天的日線；免費 Basic 方案當天 20:15（美東）後才能抓，每分鐘 5 次
# ---------------------------------------------------------------------------
MASSIVE_GROUPED_URL = "https://api.massive.com/v2/aggs/grouped/locale/us/market/stocks/{date}"
MASSIVE_READY_ET = (20, 16)


def massive_ready_ts(session_date: str) -> float:
    """Massive 免費方案可以抓 session_date 日線的最早時間（Unix 秒）。"""
    d = pd.Timestamp(session_date)
    ready = datetime(d.year, d.month, d.day, MASSIVE_READY_ET[0], MASSIVE_READY_ET[1], tzinfo=NY_TZ)
    return ready.timestamp()


def fetch_massive_daily(session_date: str, api_key: str) -> Optional[pd.DataFrame]:
    """
    取得 Massive 某交易日全美股的收盤價與成交量。
    回傳以本程式代碼格式（BRK.B → BRK-B）為索引、含 Close / Volume 欄位的 DataFrame；失敗回傳 None。
    """
    url = MASSIVE_GROUPED_URL.format(date=session_date)
    headers = {"Authorization": f"Bearer {api_key}"}
    for attempt in range(2):
        try:
            resp = requests.get(url, headers=headers, params={"adjusted": "true"}, timeout=60)
        except Exception as exc:
            print(f"[WARN] Massive 連線失敗：{exc}")
            return None
        if resp.status_code == 429 and attempt == 0:
            print("[INFO] Massive 每分鐘次數已滿，65 秒後重試...")
            time.sleep(65)
            continue
        if resp.status_code != 200:
            # 403 通常是還沒到可抓時間或 key 無效
            print(f"[WARN] Massive 回應 HTTP {resp.status_code}：{resp.text[:200]}")
            return None
        results = resp.json().get("results") or []
        if not results:
            print(f"[WARN] Massive 沒有 {session_date} 的資料（可能是休市日）")
            return None
        df = pd.DataFrame(results)
        if not {"T", "c", "v"}.issubset(df.columns):
            print("[WARN] Massive 回應格式不符")
            return None
        df["Symbol"] = df["T"].astype(str).str.replace(".", "-", regex=False)
        df = df.drop_duplicates(subset=["Symbol"]).set_index("Symbol")
        return df.rename(columns={"c": "Close", "v": "Volume"})[["Close", "Volume"]]
    return None


def merge_session_bar(
    close_df: pd.DataFrame,
    vol_df: pd.DataFrame,
    session_date: str,
    bars: pd.DataFrame,
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """把備援來源的單日收盤與成交量補進 Yahoo 的資料（Yahoo 已有的值不覆蓋）。"""
    ts = pd.Timestamp(session_date)
    if getattr(close_df.index, "tz", None) is not None:
        ts = ts.tz_localize(close_df.index.tz)
    close_row = bars["Close"].reindex(close_df.columns)
    vol_row = bars["Volume"].reindex(vol_df.columns)
    close_df = close_df.copy()
    vol_df = vol_df.copy()
    if ts in close_df.index:
        close_df.loc[ts] = close_df.loc[ts].fillna(close_row)
    else:
        close_df.loc[ts] = close_row
    if ts in vol_df.index:
        vol_df.loc[ts] = vol_df.loc[ts].fillna(vol_row)
    else:
        vol_df.loc[ts] = vol_row
    return close_df.sort_index(), vol_df.sort_index()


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

        avg_dollar_vol_m = 0.0
        if symbol in vol_df.columns:
            s_vol = vol_df[symbol].reindex(s_close.index).fillna(0.0)
            dollar_vol = (s_close * s_vol).iloc[-20:]
            avg_dollar_vol_m = float(dollar_vol.mean() / 1e6)

        if avg_dollar_vol_m < min_dollar_vol_m:
            continue

        valid_symbols.append(symbol)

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


def screen_momentum_volume_industries(
    constituents: pd.DataFrame,
    close_df: pd.DataFrame,
    vol_df: pd.DataFrame,
    group_col: str = "GICS Sub-Industry",
    return_days: int = 10,
    min_return_pct: float = 15.0,
    min_surge_stocks: int = 3,
    short_vol_days: int = 5,
    long_vol_days: int = 10,
    min_vol_increase_pct: float = 50.0,
) -> pd.DataFrame:
    """
    額外篩選機制（產業動能＋爆量）：
      1. 同一產業中，「近 return_days 交易日漲幅 >= min_return_pct%」的股票家數 > min_surge_stocks（嚴格大於，預設 > 3 檔）
      2. 符合條件 1 的產業，該產業近 short_vol_days 日平均成交量 > 近 long_vol_days 日平均成交量達 min_vol_increase_pct% 以上（預設 1.5 倍以上）
    """
    results: List[Dict[str, object]] = []
    min_required_days = max(return_days + 1, long_vol_days)

    for industry_name, group_df in constituents.groupby(group_col):
        symbols = [s for s in group_df["Symbol"].tolist() if s in close_df.columns and s in vol_df.columns]
        if not symbols:
            continue

        # 條件 1：掃描該產業中 10 天內上漲 >= 15% 的股票
        surge_list: List[str] = []
        for sym in symbols:
            s_close = close_df[sym].dropna()
            if len(s_close) < min_required_days:
                continue
            ret_pct = (float(s_close.iloc[-1]) / float(s_close.iloc[-(return_days + 1)]) - 1.0) * 100.0
            if ret_pct >= min_return_pct:
                surge_list.append(f"{sym} (+{ret_pct:.1f}%)")

        if len(surge_list) <= min_surge_stocks:
            continue

        # 條件 2：計算該產業每日總成交量，比較近 5 日均量 vs 近 10 日均量
        ind_daily_vol = vol_df[symbols].fillna(0.0).sum(axis=1)
        ind_daily_vol = ind_daily_vol[ind_daily_vol > 0]
        if len(ind_daily_vol) < long_vol_days:
            continue

        avg_vol_short = float(ind_daily_vol.iloc[-short_vol_days:].mean())
        avg_vol_long = float(ind_daily_vol.iloc[-long_vol_days:].mean())
        if avg_vol_long <= 0:
            continue

        vol_increase_pct = ((avg_vol_short / avg_vol_long) - 1.0) * 100.0
        if vol_increase_pct >= min_vol_increase_pct:
            sector_name = str(group_df["GICS Sector"].iloc[0]) if "GICS Sector" in group_df.columns else ""
            results.append(
                {
                    "GICS_Sector": sector_name,
                    "Industry": industry_name,
                    "Total_Count": len(symbols),
                    "Surge_Stock_Count": len(surge_list),
                    "Vol_5D_vs_10D_Pct": round(vol_increase_pct, 2),
                    "Surge_Tickers": ", ".join(surge_list),
                }
            )

    if not results:
        return pd.DataFrame(
            columns=[
                "GICS_Sector",
                "Industry",
                "Total_Count",
                "Surge_Stock_Count",
                "Vol_5D_vs_10D_Pct",
                "Surge_Tickers",
            ]
        )

    return pd.DataFrame(results).sort_values(
        by=["Surge_Stock_Count", "Vol_5D_vs_10D_Pct"],
        ascending=[False, False],
    ).reset_index(drop=True)


def query_gemini_tw_mapping(
    missing_rows: List[Dict[str, str]],
    api_key: str,
    model: str = "gemini-3.8-flash",
    batch_size: int = 15,
) -> List[Dict[str, str]]:
    """
    透過 Gemini REST API 批次查詢美股對應的台股供應鏈或同業概念股。
    無須額外安裝 SDK，直接使用 requests 呼叫並要求嚴格回傳 JSON。
    """
    all_results: List[Dict[str, str]] = []
    today_str = datetime.now().strftime("%Y-%m-%d")

    for idx in range(0, len(missing_rows), batch_size):
        batch = missing_rows[idx : idx + batch_size]
        stock_lines = "\n".join(
            f"- {r['Symbol']} | {r['Security']} | {r['GICS_Sector']} / {r['GICS_Sub_Industry']}"
            for r in batch
        )

        prompt = (
            "你是熟悉美股與台股供應鏈及同業比價關係的台股研究員。\n"
            "請針對以下美股清單，逐一提供最相關的台股族群名稱（TW_Theme）、"
            "3 至 5 檔最具代表性的台灣上市櫃股票（TW_Stocks，格式為「代號 名稱」，以「 / 」分隔），"
            "以及一句簡短關聯說明（Notes，註明屬於直接供應鏈或同業比價）。\n"
            "若該美股與台灣無明顯直接供應鏈，請列出台灣最相關的同產業指標股；切勿捏造不存在的台股代號。\n"
            "請嚴格回傳 JSON 陣列，每個物件包含鍵值：Symbol, TW_Theme, TW_Stocks, Notes。\n\n"
            f"美股清單：\n{stock_lines}"
        )

        payload = {
            "contents": [{"parts": [{"text": prompt}]}],
            "generationConfig": {
                "temperature": 0.2,
                "responseMimeType": "application/json",
            },
        }

        # 主模型遇 503/429/404 時自動重試並切換備援免費模型
        candidate_models = []
        for m in [model, "gemini-3.5-flash-lite", "gemini-3.1-flash-lite"]:
            if m and m not in candidate_models:
                candidate_models.append(m)

        parsed = None
        last_exc: Optional[Exception] = None

        for active_model in candidate_models:
            active_url = f"{GEMINI_API_BASE}/{active_model}:generateContent"
            for attempt in range(1, 3):
                try:
                    print(
                        f"[INFO] 呼叫 Gemini API（{active_model}，第 {attempt} 次）"
                        f"補全 {len(batch)} 檔美股之台股關聯..."
                    )
                    resp = requests.post(
                        active_url,
                        params={"key": api_key},
                        json=payload,
                        timeout=60,
                    )
                    if resp.status_code in (429, 500, 502, 503, 504):
                        last_exc = requests.HTTPError(
                            f"{resp.status_code} {resp.reason} ({active_model})",
                            response=resp,
                        )
                        print(f"[WARN] {active_model} 暫時忙碌（HTTP {resp.status_code}），等待重試...")
                        time.sleep(3.0 * attempt)
                        continue
                    resp.raise_for_status()
                    body = resp.json()
                    raw_text = body["candidates"][0]["content"]["parts"][0]["text"]
                    parsed = json.loads(raw_text)
                    if isinstance(parsed, dict):
                        parsed = [parsed]
                    break
                except Exception as exc:
                    last_exc = exc
                    break
            if parsed is not None:
                break

        if parsed is None:
            print(f"[WARN] Gemini API 查詢批次失敗（將改用 GICS 細分行業保底）：{last_exc}")
        else:
            for item in parsed:
                sym = str(item.get("Symbol", "")).strip()
                if not sym:
                    continue
                all_results.append(
                    {
                        "Symbol": sym,
                        "TW_Theme": str(item.get("TW_Theme", "")).strip(),
                        "TW_Stocks": str(item.get("TW_Stocks", "")).strip(),
                        "Notes": str(item.get("Notes", "")).strip(),
                        "Updated_At": today_str,
                        "Needs_Review": "Y",
                    }
                )

        if idx + batch_size < len(missing_rows):
            time.sleep(1.0)

    return all_results


def load_ai_cache(ai_cache_path: Path) -> pd.DataFrame:
    """讀取本地 AI 台股對照快取檔。"""
    cols = ["Symbol", "TW_Theme", "TW_Stocks", "Notes", "Updated_At", "Needs_Review"]
    if ai_cache_path.exists():
        df = pd.read_csv(ai_cache_path, dtype=str).fillna("")
        for c in cols:
            if c not in df.columns:
                df[c] = ""
        return df[cols].drop_duplicates("Symbol", keep="last").reset_index(drop=True)
    return pd.DataFrame(columns=cols)


def save_ai_cache(ai_cache_path: Path, cache_df: pd.DataFrame, new_items: List[Dict[str, str]]) -> pd.DataFrame:
    """將新查到的 AI 對照結果合併並寫回快取檔。"""
    if not new_items:
        return cache_df

    new_df = pd.DataFrame(new_items)
    combined = pd.concat([cache_df, new_df], ignore_index=True)
    combined = combined.drop_duplicates("Symbol", keep="last").sort_values("Symbol").reset_index(drop=True)
    ai_cache_path.parent.mkdir(parents=True, exist_ok=True)
    combined.to_csv(ai_cache_path, index=False, encoding="utf-8-sig")
    print(f"[INFO] 已將 {len(new_items)} 筆新查詢結果寫入 AI 快取：{ai_cache_path}")
    return combined


def attach_tw_mapping(
    new_high_df: pd.DataFrame,
    tw_map_path: Optional[Path],
    ai_cache_path: Path,
    enable_ai: bool = True,
    gemini_model: str = "gemini-3.8-flash",
) -> pd.DataFrame:
    """
    三層台股對照邏輯：
      1. 優先比對 tw_mapping.csv 中的人工核心美股（Symbol）；
      2. 未命中者查詢 output/tw_ai_cache.csv；若快取也沒有且已設定 GEMINI_API_KEY，自動呼叫 Gemini API 補全並寫入快取；
      3. 仍未命中者，退回 tw_mapping.csv 的 GICS_Sub_Industry 細分行業保底對照。
    """
    if new_high_df.empty:
        return new_high_df

    result = new_high_df.copy()
    result["TW_Theme"] = ""
    result["TW_Stocks"] = ""
    result["TW_Match_Level"] = ""

    tw_df = pd.DataFrame()
    if tw_map_path is not None and tw_map_path.exists():
        tw_df = pd.read_csv(tw_map_path, dtype=str).fillna("")

    # 第一層：tw_mapping.csv 人工核心個股對照
    if not tw_df.empty and "Symbol" in tw_df.columns:
        sym_rows = tw_df[tw_df["Symbol"].str.strip() != ""].drop_duplicates("Symbol")
        sym_theme = dict(zip(sym_rows["Symbol"].str.strip(), sym_rows.get("TW_Theme", "")))
        sym_stocks = dict(zip(sym_rows["Symbol"].str.strip(), sym_rows.get("TW_Stocks", "")))
        hit_sym = result["Symbol"].isin(sym_stocks)
        result.loc[hit_sym, "TW_Theme"] = result.loc[hit_sym, "Symbol"].map(sym_theme)
        result.loc[hit_sym, "TW_Stocks"] = result.loc[hit_sym, "Symbol"].map(sym_stocks)
        result.loc[hit_sym, "TW_Match_Level"] = "個股"

    # 第二層：AI 快取 ＋ Gemini API 自動補全
    ai_cache_df = load_ai_cache(ai_cache_path)
    cached_syms = set(ai_cache_df["Symbol"].str.strip()) if not ai_cache_df.empty else set()

    unmatched_mask = result["TW_Match_Level"] == ""
    missing_for_ai = result.loc[unmatched_mask & (~result["Symbol"].isin(cached_syms))]

    api_key = os.environ.get("GEMINI_API_KEY", "").strip()
    if enable_ai and not missing_for_ai.empty:
        if api_key:
            missing_rows = missing_for_ai[
                ["Symbol", "Security", "GICS_Sector", "GICS_Sub_Industry"]
            ].to_dict(orient="records")
            new_ai_items = query_gemini_tw_mapping(
                missing_rows=missing_rows,
                api_key=api_key,
                model=gemini_model,
            )
            ai_cache_df = save_ai_cache(ai_cache_path, ai_cache_df, new_ai_items)
        else:
            print(
                f"[INFO] 尚有 {len(missing_for_ai)} 檔創高美股未收錄於個股表，未偵測到 GEMINI_API_KEY，改以 GICS 細分行業保底。"
            )

    if not ai_cache_df.empty:
        ai_theme = dict(zip(ai_cache_df["Symbol"].str.strip(), ai_cache_df["TW_Theme"]))
        ai_stocks = dict(zip(ai_cache_df["Symbol"].str.strip(), ai_cache_df["TW_Stocks"]))
        hit_ai = (result["TW_Match_Level"] == "") & (result["Symbol"].isin(ai_stocks))
        result.loc[hit_ai, "TW_Theme"] = result.loc[hit_ai, "Symbol"].map(ai_theme)
        result.loc[hit_ai, "TW_Stocks"] = result.loc[hit_ai, "Symbol"].map(ai_stocks)
        result.loc[hit_ai, "TW_Match_Level"] = "AI快取"

    # 第三層：tw_mapping.csv 的 GICS 細分行業保底對照
    if not tw_df.empty and "GICS_Sub_Industry" in tw_df.columns:
        if "Symbol" in tw_df.columns:
            sub_rows = tw_df[
                (tw_df["Symbol"].str.strip() == "")
                & (tw_df["GICS_Sub_Industry"].str.strip() != "")
            ].drop_duplicates("GICS_Sub_Industry")
        else:
            sub_rows = tw_df[tw_df["GICS_Sub_Industry"].str.strip() != ""].drop_duplicates(
                "GICS_Sub_Industry"
            )
        sub_theme = dict(
            zip(sub_rows["GICS_Sub_Industry"].str.strip(), sub_rows.get("TW_Theme", ""))
        )
        sub_stocks = dict(
            zip(sub_rows["GICS_Sub_Industry"].str.strip(), sub_rows.get("TW_Stocks", ""))
        )
        hit_sub = (result["TW_Match_Level"] == "") & (result["GICS_Sub_Industry"].isin(sub_stocks))
        result.loc[hit_sub, "TW_Theme"] = result.loc[hit_sub, "GICS_Sub_Industry"].map(sub_theme)
        result.loc[hit_sub, "TW_Stocks"] = result.loc[hit_sub, "GICS_Sub_Industry"].map(sub_stocks)
        result.loc[hit_sub, "TW_Match_Level"] = "細分行業"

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


def build_line_message(
    trade_date: str,
    lookback_days: int,
    total_valid: int,
    sector_summary: pd.DataFrame,
    subindustry_summary: pd.DataFrame,
    new_high_df: pd.DataFrame,
    momentum_vol_df: Optional[pd.DataFrame] = None,
    max_stocks: int = 15,
    data_note: str = "",
) -> str:
    """組合適合手機閱讀的 LINE 每日看盤推播訊息（自動控制於 5,000 字內）。"""
    total_highs = len(new_high_df)
    ratio = (total_highs / total_valid * 100.0) if total_valid else 0.0

    lines: List[str] = [
        f"📈 美股 S&P 500 創 {lookback_days} 日新高快報",
        f"交易日：{trade_date}",
        f"創高家數：{total_highs} / {total_valid} 檔（占比 {ratio:.2f}%）",
    ]
    if data_note:
        lines.append(data_note)

    if new_high_df.empty:
        lines.append("\n今日無符合條件的創高個股。")
        return "\n".join(lines)

    # 1. 最強 GICS 大產業 Top 3
    top_sectors = sector_summary[sector_summary["New_High_Count"] > 0].head(3)
    lines.append("\n🔥 強勢大產業 Top 3")
    for idx, row in enumerate(top_sectors.itertuples(index=False), start=1):
        lines.append(
            f"{idx}. {row.GICS_Sector}：{row.New_High_Count}/{row.Total_Count} 檔（{row.New_High_Ratio_Pct:.1f}%）"
        )

    # 2. 最強 GICS 細分行業 Top 5
    top_subs = subindustry_summary[subindustry_summary["New_High_Count"] > 0].head(5)
    lines.append("\n🏆 強勢細分行業 Top 5")
    for idx, row in enumerate(top_subs.itertuples(index=False), start=1):
        lines.append(
            f"{idx}. {row.GICS_Sub_Industry}（{row.New_High_Count}/{row.Total_Count}, {row.New_High_Ratio_Pct:.1f}%）\n   美股：{row.Tickers}"
        )

    # 3. 創高美股與對應台股供應鏈
    lines.append(f"\n🇹🇼 創高美股與台股關聯（顯示前 {min(total_highs, max_stocks)} 檔）")
    for row in new_high_df.head(max_stocks).itertuples(index=False):
        theme = getattr(row, "TW_Theme", "") or ""
        stocks = getattr(row, "TW_Stocks", "") or ""
        level = getattr(row, "TW_Match_Level", "") or ""
        if stocks:
            tag = f"[{level}] " if level else ""
            lines.append(f"• {row.Symbol}（{row.GICS_Sub_Industry}）\n  {tag}{theme}：{stocks}")
        else:
            lines.append(f"• {row.Symbol}（{row.GICS_Sub_Industry}）")

    if total_highs > max_stocks:
        lines.append(f"\n…其餘 {total_highs - max_stocks} 檔請至 GitHub output/{trade_date}/new_high_stocks.csv 查看。")

    # 4. 額外篩選：10 日漲幅 >= 15%（>3檔）且 5 日均量 > 10 日均量 50%+ 的爆量產業
    if momentum_vol_df is not None and not momentum_vol_df.empty:
        lines.append("\n⚡ 爆量飆漲產業警報（10日漲15% > 3檔 & 5日均量+50%）")
        for row in momentum_vol_df.head(5).itertuples(index=False):
            lines.append(
                f"• {row.Industry}：{row.Surge_Stock_Count} 檔達標，量增 +{row.Vol_5D_vs_10D_Pct:.1f}%\n  {row.Surge_Tickers}"
            )

    msg = "\n".join(lines)
    if len(msg) > 4800:
        msg = msg[:4780] + "\n…（訊息過長已截斷，完整明細請見 GitHub CSV）"
    return msg


def send_line_message(text: str) -> None:
    """
    透過 LINE Messaging API 發送每日快報：
      - 若設定 LINE_CHANNEL_ACCESS_TOKEN 與 LINE_USER_ID：精準推播給指定用戶（Push）
      - 若僅設定 LINE_CHANNEL_ACCESS_TOKEN：群發給官方帳號所有好友（Broadcast）
    """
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
        url = LINE_PUSH_URL
        payload = {"to": user_id, "messages": messages}
        mode = "Push"
    else:
        url = LINE_BROADCAST_URL
        payload = {"messages": messages}
        mode = "Broadcast"

    try:
        resp = requests.post(url, headers=headers, json=payload, timeout=20)
        resp.raise_for_status()
        print(f"[INFO] LINE 推播成功（模式：{mode}）！")
    except Exception as exc:
        print(f"[WARN] LINE 推播失敗：{exc}")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="S&P 500 每日 200 日收盤新高、GICS 類股強勢度統計與台股對照"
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
        help="選填：台股對照表 CSV 路徑（含 Symbol 與 GICS_Sub_Industry 欄位）",
    )
    parser.add_argument(
        "--ai-cache",
        type=Path,
        default=None,
        help="選填：Gemini API 查詢快取 CSV 路徑（預設：<output-dir>/tw_ai_cache.csv）",
    )
    parser.add_argument(
        "--gemini-model",
        type=str,
        default=os.environ.get("GEMINI_MODEL", "gemini-3.8-flash"),
        help="Gemini API 模型名稱（預設：gemini-3.8-flash）",
    )
    parser.add_argument(
        "--no-ai",
        action="store_true",
        help="停用 Gemini API 自動補全，僅使用本地 tw_mapping.csv 與既有快取",
    )
    parser.add_argument(
        "--no-line",
        action="store_true",
        help="停用 LINE 每日推播",
    )
    parser.add_argument(
        "--max-wait-min",
        type=int,
        default=30,
        help="Yahoo 資料還沒到最新交易日時，最多等幾分鐘重抓（預設：30，每 10 分鐘一次；有 MASSIVE_API_KEY 時會等到 Massive 可抓為止，最多 4 小時）",
    )
    parser.add_argument(
        "--allow-stale",
        action="store_true",
        help="資料不是最新交易日也照樣產出報表（手動補跑舊資料用）",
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
    ai_cache_path = args.ai_cache or (args.output_dir / "tw_ai_cache.csv")

    # 1. 取得成分股與 GICS 分類
    constituents = fetch_sp500_constituents(
        cache_path=cache_path,
        force_refresh=args.refresh_cache,
    )

    # 2. 下載近一年還原收盤價與成交量（確保涵蓋至少 200 個交易日）
    expected_date = expected_us_session()
    massive_key = os.environ.get("MASSIVE_API_KEY", "").strip()
    start_ts = time.time()
    # 有 Massive key 時，Yahoo 抓不到就一路等到 Massive 可以抓（免費方案約美東 20:16）
    if massive_key:
        deadline = min(max(start_ts + args.max_wait_min * 60, massive_ready_ts(expected_date)), start_ts + 4 * 3600)
    else:
        deadline = start_ts + args.max_wait_min * 60
    data_source = "Yahoo"
    while True:
        close_df, vol_df = download_price_history(
            tickers=constituents["Symbol"].tolist(),
            period="1y",
            batch_size=100,
            pause_sec=1.0,
        )
        trade_date = resolve_trade_date(close_df)
        print(f"[INFO] 應有交易日：{expected_date}｜Yahoo 最新交易日：{trade_date}")
        if trade_date is not None and trade_date >= expected_date:
            # 美股盤中手動執行時，Yahoo 會給當天未收盤的半根 K 線，不算
            trade_date = expected_date
            break
        if massive_key and time.time() >= massive_ready_ts(expected_date):
            break
        if time.time() + 600 > deadline:
            break
        print("[INFO] Yahoo 還沒有最新收盤資料，10 分鐘後重抓...")
        time.sleep(600)

    if (trade_date is None or trade_date < expected_date) and massive_key:
        wait_sec = massive_ready_ts(expected_date) - time.time()
        if 0 < wait_sec <= max(deadline - time.time(), 0) + 60:
            print(f"[INFO] 等 {wait_sec / 60:.0f} 分鐘到 Massive 可抓的時間...")
            time.sleep(wait_sec)
        print(f"[INFO] 改用 Massive 抓 {expected_date} 收盤...")
        bars = fetch_massive_daily(expected_date, massive_key)
        if bars is not None:
            merged_close, merged_vol = merge_session_bar(close_df, vol_df, expected_date, bars)
            if resolve_trade_date(merged_close) == expected_date:
                close_df, vol_df = merged_close, merged_vol
                trade_date = expected_date
                data_source = "Massive"
                print(f"[INFO] 已用 Massive 補上 {expected_date} 收盤")
            else:
                print("[WARN] Massive 的資料涵蓋不到九成成分股，不採用")

    if trade_date is None or (trade_date < expected_date and not args.allow_stale):
        waited = (time.time() - start_ts) / 60
        tried = "Yahoo 和 Massive 都" if massive_key else "Yahoo "
        msg = (
            f"⚠️ S&P 500 新高快報暫停\n"
            f"應報美股 {expected_date} 收盤，但 {tried}還沒有這天的資料"
            f"（Yahoo 最新只到 {trade_date or '無資料'}），等了 {waited:.0f} 分鐘，今天不發舊資料。"
        )
        print("[ERROR] " + msg.replace("\n", " "))
        if not args.no_line:
            send_line_message(msg)
        sys.exit(1)

    # 只用到 trade_date 為止的資料，且排除當天沒有收盤價的個股，
    # 避免某檔股票拿舊日期的收盤價被算成「今天創新高」
    close_df = close_df.loc[:trade_date]
    vol_df = vol_df.loc[:trade_date]
    has_bar = close_df.iloc[-1].notna()
    missing = sorted(close_df.columns[~has_bar].tolist())
    if missing:
        print(f"[WARN] {len(missing)} 檔在 {trade_date} 沒有收盤價，本次不列入：{', '.join(missing[:20])}")
    close_df = close_df.loc[:, has_bar]
    vol_df = vol_df.loc[:, vol_df.columns.isin(close_df.columns)]

    # 3. 篩選 200 日收盤新高並執行三層台股對照
    valid_universe, new_high_df = screen_n_day_highs(
        constituents=constituents,
        close_df=close_df,
        vol_df=vol_df,
        lookback_days=args.lookback,
        min_dollar_vol_m=args.min_dollar_vol,
    )
    new_high_df = attach_tw_mapping(
        new_high_df=new_high_df,
        tw_map_path=args.tw_map,
        ai_cache_path=ai_cache_path,
        enable_ai=not args.no_ai,
        gemini_model=args.gemini_model,
    )

    # 3.5 額外篩選：同產業 10 日漲 15% 超過 3 檔，且 5 日均量 > 20 日均量 50% 以上
    momentum_vol_df = screen_momentum_volume_industries(
        constituents=constituents,
        close_df=close_df,
        vol_df=vol_df,
        group_col="GICS Sub-Industry",
        return_days=10,
        min_return_pct=15.0,
        min_surge_stocks=3,
        short_vol_days=5,
        long_vol_days=20,
        min_vol_increase_pct=50.0,
    )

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

    # 5. 輸出 CSV 與累積歷史紀錄
    daily_dir = args.output_dir / trade_date
    daily_dir.mkdir(parents=True, exist_ok=True)

    new_high_df.to_csv(daily_dir / "new_high_stocks.csv", index=False, encoding="utf-8-sig")
    sector_summary.to_csv(daily_dir / "gics_sector_summary.csv", index=False, encoding="utf-8-sig")
    subindustry_summary.to_csv(
        daily_dir / "gics_subindustry_summary.csv", index=False, encoding="utf-8-sig"
    )
    momentum_vol_df.to_csv(
        daily_dir / "momentum_volume_industries.csv", index=False, encoding="utf-8-sig"
    )
    append_history(args.output_dir / "sector_breadth_history.csv", trade_date, sector_summary)

    # 6. 終端機列印重點摘要（GitHub Actions Log 可直接閱讀）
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

    print("\n【今日創高美股與台股供應鏈對照（前 25 檔）】")
    if new_high_df.empty:
        print("今日無創高個股。")
    else:
        show_cols = [
            "Symbol",
            "GICS_Sub_Industry",
            "TW_Match_Level",
            "TW_Theme",
            "TW_Stocks",
        ]
        print(new_high_df[show_cols].head(25).to_string(index=False))

    print("\n【爆量飆漲產業（10日漲15% > 3檔 且 5日均量 > 20日均量 50%+）】")
    if momentum_vol_df.empty:
        print("今日無符合條件之爆量飆漲產業。")
    else:
        print(momentum_vol_df.to_string(index=False))

    # 7. 發送 LINE 每日看盤推播
    if not args.no_line:
        line_text = build_line_message(
            trade_date=trade_date,
            lookback_days=args.lookback,
            total_valid=total_valid,
            sector_summary=sector_summary,
            subindustry_summary=subindustry_summary,
            new_high_df=new_high_df,
            momentum_vol_df=momentum_vol_df,
            data_note=(
                f"ℹ️ Yahoo 沒有 {trade_date} 收盤，最新一天改用 Massive 的資料"
                if data_source == "Massive"
                else ""
            ),
        )
        send_line_message(line_text)

    print(f"\n[DONE] 完整報表已輸出至：{daily_dir.resolve()}")


if __name__ == "__main__":
    main()
