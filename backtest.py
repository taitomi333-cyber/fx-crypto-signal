"""
backtest.py — BTC/USDT 15m SMA20/50 × RSI14 バックテストスクリプト

使い方:
    python3 backtest.py

データ: Binance パブリックAPI (APIキー不要)
テクニカル指標: ta (pandas_ta 互換のPython 3.9対応ライブラリ)
"""

import time
import ccxt
import pandas as pd
import ta

# ──────────────────────────────────────────
# 設定
# ──────────────────────────────────────────
SYMBOL      = "BTC/USDT"
TIMEFRAME   = "15m"
LIMIT       = 1000        # 取得するローソク足の本数
SMA_SHORT   = 20
SMA_LONG    = 50
RSI_PERIOD  = 14
RSI_BUY     = 50.0        # 買い：RSI ≥ この値
RSI_SELL    = 50.0        # 売り：RSI ≤ この値

# バックテスト用 ATR 倍率
ATR_SL_MULT = 1.5
ATR_TP_MULT = 2.0
ATR_PERIOD  = 14

MAX_RETRY   = 3           # API リトライ回数
RETRY_SLEEP = 5           # リトライ間隔（秒）


# ──────────────────────────────────────────
# データ取得（リトライ付き）
# ──────────────────────────────────────────
def fetch_ohlcv(symbol: str, timeframe: str, limit: int) -> pd.DataFrame:
    """Binance パブリック API から OHLCV データを取得する（リトライ付き）"""
    exchange = ccxt.binance({"enableRateLimit": True})

    for attempt in range(1, MAX_RETRY + 1):
        try:
            raw = exchange.fetch_ohlcv(symbol, timeframe=timeframe, limit=limit)
            df = pd.DataFrame(
                raw, columns=["timestamp", "open", "high", "low", "close", "volume"]
            )
            df["timestamp"] = (
                pd.to_datetime(df["timestamp"], unit="ms", utc=True)
                .dt.tz_convert("Asia/Tokyo")
            )
            df.set_index("timestamp", inplace=True)
            return df

        except (ccxt.NetworkError, ccxt.RequestTimeout) as e:
            print(f"  ⚠️  API 取得失敗 (試行 {attempt}/{MAX_RETRY}): {e}")
            if attempt < MAX_RETRY:
                print(f"  ⏳  {RETRY_SLEEP} 秒後にリトライします...")
                time.sleep(RETRY_SLEEP)
            else:
                raise RuntimeError(f"API 取得に {MAX_RETRY} 回失敗しました。") from e

        except ccxt.ExchangeError as e:
            raise RuntimeError(f"取引所エラー: {e}") from e


# ──────────────────────────────────────────
# テクニカル指標（ta ライブラリ使用）
# ──────────────────────────────────────────
def add_indicators(df: pd.DataFrame) -> pd.DataFrame:
    """SMA・RSI・ATR を ta ライブラリで追加する"""
    df = df.copy()
    df[f"sma{SMA_SHORT}"] = ta.trend.sma_indicator(df["close"], window=SMA_SHORT)
    df[f"sma{SMA_LONG}"]  = ta.trend.sma_indicator(df["close"], window=SMA_LONG)
    df["rsi"]             = ta.momentum.rsi(df["close"], window=RSI_PERIOD)
    df["atr"]             = ta.volatility.average_true_range(
                                df["high"], df["low"], df["close"], window=ATR_PERIOD
                            )
    df.dropna(inplace=True)
    return df


# ──────────────────────────────────────────
# シグナル生成
# ──────────────────────────────────────────
def generate_signals(df: pd.DataFrame) -> pd.DataFrame:
    """クロスオーバー + RSI フィルターでシグナル列を追加する"""
    df = df.copy()
    s  = df[f"sma{SMA_SHORT}"]
    lg = df[f"sma{SMA_LONG}"]
    r  = df["rsi"]

    prev_above = s.shift(1) > lg.shift(1)
    curr_above = s > lg

    gc = (~prev_above) & curr_above  & (r >= RSI_BUY)   # ゴールデンクロス（買い）
    dc =  prev_above  & (~curr_above) & (r <= RSI_SELL)  # デッドクロス（売り）

    df["signal"] = 0
    df.loc[gc, "signal"] =  1   # BUY
    df.loc[dc, "signal"] = -1   # SELL
    return df


# ──────────────────────────────────────────
# バックテスト
# ──────────────────────────────────────────
def run_backtest(df: pd.DataFrame) -> dict:
    """
    簡易バックテスト:
    - 1ポジションずつ（シグナルでエントリー、SL/TP or 反転シグナルでクローズ）
    - ATR ベースの固定 SL / TP
    """
    position    = 0
    entry_price = 0.0
    sl = tp     = 0.0
    trades      = []

    for idx, row in df.iterrows():
        sig = row["signal"]

        # ノーポジ：エントリー
        if position == 0 and sig != 0:
            position    = sig
            entry_price = row["close"]
            sl = entry_price - sig * row["atr"] * ATR_SL_MULT
            tp = entry_price + sig * row["atr"] * ATR_TP_MULT
            continue

        # ポジションあり：クローズ判定
        if position != 0:
            close  = row["close"]
            hit_tp = (close >= tp) if position == 1 else (close <= tp)
            hit_sl = (close <= sl) if position == 1 else (close >= sl)

            exit_reason = exit_price = None
            if hit_tp:
                exit_price, exit_reason = tp, "TP"
            elif hit_sl:
                exit_price, exit_reason = sl, "SL"
            elif sig == -position:
                exit_price, exit_reason = close, "SIGNAL"

            if exit_reason:
                pnl = (exit_price - entry_price) * position
                trades.append({
                    "exit_time"  : idx,
                    "side"       : "BUY" if position == 1 else "SELL",
                    "entry_price": entry_price,
                    "exit_price" : exit_price,
                    "pnl_pct"    : pnl / entry_price * 100,
                    "reason"     : exit_reason,
                })
                # 反転シグナルの場合はそのままエントリー
                if exit_reason == "SIGNAL":
                    position    = sig
                    entry_price = close
                    sl = entry_price - sig * row["atr"] * ATR_SL_MULT
                    tp = entry_price + sig * row["atr"] * ATR_TP_MULT
                else:
                    position = 0

    if not trades:
        return {"total": 0}

    res_df     = pd.DataFrame(trades)
    wins       = res_df[res_df["pnl_pct"] > 0]
    losses     = res_df[res_df["pnl_pct"] <= 0]
    total_win  = wins["pnl_pct"].sum()
    total_loss = abs(losses["pnl_pct"].sum())
    pf         = total_win / total_loss if total_loss > 0 else float("inf")

    return {
        "total"         : len(res_df),
        "wins"          : len(wins),
        "losses"        : len(losses),
        "win_rate"      : len(wins) / len(res_df) * 100,
        "profit_factor" : pf,
        "avg_win_pct"   : wins["pnl_pct"].mean()   if len(wins)   else 0.0,
        "avg_loss_pct"  : losses["pnl_pct"].mean() if len(losses) else 0.0,
        "trades"        : res_df,
    }


# ──────────────────────────────────────────
# エントリポイント
# ──────────────────────────────────────────
def main():
    print(f"📥  {SYMBOL} {TIMEFRAME} データ取得中 (最大 {LIMIT} 本)...")
    try:
        df = fetch_ohlcv(SYMBOL, TIMEFRAME, LIMIT)
    except RuntimeError as e:
        print(f"❌  {e}")
        return

    print(f"    取得完了: {len(df)} 本  ({df.index[0]} ～ {df.index[-1]})")

    df = add_indicators(df)
    df = generate_signals(df)

    signal_count = (df["signal"] != 0).sum()
    print(f"\n🔍  シグナル発生数: {signal_count} 回")

    res = run_backtest(df)

    if res["total"] == 0:
        print("⚠️   対象期間内にトレードが発生しませんでした。")
        return

    sep = "=" * 54
    print(f"\n{sep}")
    print("📊  バックテスト結果")
    print(sep)
    print(f"  対象期間            : {df.index[0].date()} ～ {df.index[-1].date()}")
    print(f"  総トレード数        : {res['total']} 回")
    print(f"  勝ちトレード数      : {res['wins']} 回")
    print(f"  負けトレード数      : {res['losses']} 回")
    print(f"  勝率                : {res['win_rate']:.1f} %")
    print(f"  プロフィットファクタ: {res['profit_factor']:.2f}")
    print(f"  平均利益 (%)        : +{res['avg_win_pct']:.3f} %")
    print(f"  平均損失 (%)        : {res['avg_loss_pct']:.3f} %")
    print(sep)

    print("\n📋  直近トレード (最大10件):")
    cols = ["exit_time", "side", "entry_price", "exit_price", "pnl_pct", "reason"]
    print(res["trades"][cols].tail(10).to_string(index=False))
    print()


if __name__ == "__main__":
    main()
