"""
notifier.py — BTC/USDT 15m SMA20/50 × RSI14 エントリーシグナル Slack 通知スクリプト

使い方（単発実行）:
    python3 notifier.py

使い方（GitHub Actions）:
    cron: '*/15 * * * *' で本スクリプトを実行し、Slackへ通知します。
    環境変数 SLACK_WEBHOOK_URL を GitHub Secrets から渡してください。

設定:
    .env ファイルまたは環境変数に SLACK_WEBHOOK_URL を設定してください。
"""

import os
import time
import random
import logging
import sys
from datetime import datetime, timezone, timedelta
from typing import Optional

import ccxt
import pandas as pd
import ta
import requests
from dotenv import load_dotenv

# ──────────────────────────────────────────
# 設定
# ──────────────────────────────────────────
load_dotenv()

SLACK_WEBHOOK_URL  = os.getenv("SLACK_WEBHOOK_URL", "")
SYMBOL             = "BTC/USDT"
TIMEFRAME          = "15m"
CANDLE_FETCH_LIMIT = 100       # 指標計算に必要な本数（SMA50 + バッファ）

SMA_SHORT  = 20
SMA_LONG   = 50
RSI_PERIOD = 14
RSI_BUY    = 50.0
RSI_SELL   = 50.0

MAX_RETRY   = 3
RETRY_SLEEP = 10   # API・Slack リトライ間隔（秒）

JST = timezone(timedelta(hours=9))

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
)
log = logging.getLogger(__name__)


# ──────────────────────────────────────────
# データ取得（リトライ付き）
# ──────────────────────────────────────────
def fetch_ohlcv(symbol: str, timeframe: str, limit: int) -> pd.DataFrame:
    """Kraken パブリック API から OHLCV データを取得する（指数バックオフ＋ジッター付きリトライ）"""
    exchange = ccxt.kraken({"enableRateLimit": True})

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
            log.warning("API 取得失敗 (試行 %d/%d): %s", attempt, MAX_RETRY, e)
            if attempt < MAX_RETRY:
                # 指数バックオフ: 基本待機 = RETRY_SLEEP * 2^(attempt-1) にジッターを加算
                backoff = RETRY_SLEEP * (2 ** (attempt - 1))
                jitter  = random.uniform(0, backoff * 0.3)  # ±30% のジッター
                wait    = backoff + jitter
                log.info("%.1f 秒後にリトライします... (試行 %d/%d)", wait, attempt, MAX_RETRY)
                time.sleep(wait)
            else:
                raise RuntimeError(
                    f"API 取得に {MAX_RETRY} 回失敗しました。"
                ) from e

        except ccxt.ExchangeError as e:
            raise RuntimeError(f"取引所エラー: {e}") from e


# ──────────────────────────────────────────
# 指標・シグナル計算（ta ライブラリ使用）
# ──────────────────────────────────────────
def compute_signal(df: pd.DataFrame) -> Optional[dict]:
    """
    確定済みの2本前の足（curr = df.iloc[-2]）でシグナルを判定する。
    最新足（df.iloc[-1]）は形成途中のため使用しない。
    シグナルがあれば辞書を返す。なければ None。
    """
    df = df.copy()
    df[f"sma{SMA_SHORT}"] = ta.trend.sma_indicator(df["close"], window=SMA_SHORT)
    df[f"sma{SMA_LONG}"]  = ta.trend.sma_indicator(df["close"], window=SMA_LONG)
    df["rsi"]             = ta.momentum.rsi(df["close"], window=RSI_PERIOD)
    df.dropna(inplace=True)

    if len(df) < 3:
        log.warning("有効な足データが不足しています（%d 本）", len(df))
        return None

    # iloc[-1]: 形成中（未確定）の最新足 → 使用しない
    # iloc[-2]: 直前の確定足 = curr
    # iloc[-3]: 2本前の確定足 = prev
    prev = df.iloc[-3]
    curr = df.iloc[-2]

    prev_above = prev[f"sma{SMA_SHORT}"] > prev[f"sma{SMA_LONG}"]
    curr_above = curr[f"sma{SMA_SHORT}"] > curr[f"sma{SMA_LONG}"]

    # ゴールデンクロス（買いシグナル）
    if (not prev_above) and curr_above and curr["rsi"] >= RSI_BUY:
        return {
            "action"   : "BUY",
            "cross"    : "上抜け",
            "price"    : curr["close"],
            "rsi"      : curr["rsi"],
            "timestamp": curr.name,
        }

    # デッドクロス（売りシグナル）
    if prev_above and (not curr_above) and curr["rsi"] <= RSI_SELL:
        return {
            "action"   : "SELL",
            "cross"    : "下抜け",
            "price"    : curr["close"],
            "rsi"      : curr["rsi"],
            "timestamp": curr.name,
        }

    return None


# ──────────────────────────────────────────
# Slack 通知
# ──────────────────────────────────────────
def build_slack_message(sig: dict) -> str:
    """要件定義のフォーマットに従い Slack 通知テキストを組み立てる"""
    action_ja = "買い (BUY)" if sig["action"] == "BUY" else "売り (SELL)"
    ts_str    = sig["timestamp"].strftime("%Y-%m-%d %H:%M")
    return (
        f"🚨 【エントリーシグナル発生】 {SYMBOL}\n"
        f"・現在価格: {sig['price']:,.2f} USDT\n"
        f"・アクション: {action_ja}\n"
        f"・発生日時: {ts_str}\n"
        f"\n"
        f"💡 【エントリー根拠】\n"
        f"15分足において、短期移動平均線({SMA_SHORT})が長期移動平均線({SMA_LONG})を"
        f"{sig['cross']}しました。\n"
        f"同時にRSIが{sig['rsi']:.2f}であり、トレンド条件を満たしたためです。"
    )


def send_slack(message: str) -> bool:
    """Slack Incoming Webhook へメッセージを送信する（リトライ付き）"""
    if not SLACK_WEBHOOK_URL:
        log.warning("SLACK_WEBHOOK_URL が未設定のため通知をスキップします。")
        log.info("[DRY RUN] 送信予定メッセージ:\n%s", message)
        return False

    for attempt in range(1, MAX_RETRY + 1):
        try:
            res = requests.post(
                SLACK_WEBHOOK_URL,
                json={"text": message},
                timeout=10,
            )
            if res.status_code == 200:
                log.info("✅  Slack 通知を送信しました。")
                return True
            else:
                log.error(
                    "Slack 送信失敗 (試行 %d/%d): status=%s  body=%s",
                    attempt, MAX_RETRY, res.status_code, res.text,
                )
                if attempt < MAX_RETRY:
                    time.sleep(RETRY_SLEEP)

        except requests.Timeout:
            log.warning("Slack 送信タイムアウト (試行 %d/%d)", attempt, MAX_RETRY)
            if attempt < MAX_RETRY:
                time.sleep(RETRY_SLEEP)

        except requests.RequestException as e:
            log.error("Slack 送信エラー: %s", e)
            break

    log.error("Slack への通知に失敗しました。")
    return False


# ──────────────────────────────────────────
# メイン（単発実行）
# ──────────────────────────────────────────
def main():
    sep = "=" * 56
    log.info(sep)
    log.info("🚀  BTC/USDT エントリーシグナル判定 開始")
    log.info("    シンボル         : %s", SYMBOL)
    log.info("    タイムフレーム   : %s", TIMEFRAME)
    log.info("    Slack 設定       : %s", "有効" if SLACK_WEBHOOK_URL else "未設定（DRY RUN）")
    log.info(sep)

    try:
        log.info("🔍  最新データ取得中...")
        df  = fetch_ohlcv(SYMBOL, TIMEFRAME, CANDLE_FETCH_LIMIT)
        sig = compute_signal(df)

        now_jst = datetime.now(JST).strftime("%Y-%m-%d %H:%M")

        if sig:
            log.info(
                "⚡  シグナル検知: %s  価格=%.2f  RSI=%.2f",
                sig["action"], sig["price"], sig["rsi"],
            )
            msg = build_slack_message(sig)
            send_slack(msg)
        else:
            log.info("[%s] シグナルなし — 通知なしで終了します。", now_jst)

    except RuntimeError as e:
        log.error("データ取得エラー: %s", e)
        sys.exit(1)
    except ccxt.ExchangeError as e:
        log.error("取引所エラー: %s", e)
        sys.exit(1)
    except Exception as e:
        log.exception("予期しないエラー: %s", e)
        sys.exit(1)

    log.info("✅  処理完了。")


if __name__ == "__main__":
    main()
