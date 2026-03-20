"""
백테스트 엔진
- 과거 데이터로 전략 시뮬레이션
- 기존 룰 베이스 + LLM 분석 로직 재활용
- 결과 시각화 및 통계 출력
"""

import asyncio
import argparse
from datetime import datetime, timedelta
from dataclasses import dataclass, field

import pandas as pd
import numpy as np
import ccxt

from config import Config
from indicators.technical import calculate_indicators, IndicatorResult
from rules.engine import RuleEngine
from risk.manager import RiskManager
from state_graph.states import MarketState, MarketContext
from llm.analyst import LLMAnalyst
from utils.logger import logger


@dataclass
class Trade:
    """개별 거래 기록"""
    entry_time: datetime
    exit_time: datetime | None = None
    symbol: str = ""
    side: str = ""  # "long" / "short"
    entry_price: float = 0.0
    exit_price: float = 0.0
    stop_loss: float = 0.0
    take_profit: float = 0.0
    position_size: float = 0.0
    leverage: int = 1
    pnl: float = 0.0
    pnl_pct: float = 0.0
    result: str = ""  # "win" / "loss"
    reason: str = ""
    confidence: float = 0.0


@dataclass
class BacktestResult:
    """백테스트 결과"""
    symbol: str
    period: str
    initial_balance: float
    final_balance: float
    total_trades: int
    wins: int
    losses: int
    win_rate: float
    total_pnl: float
    total_pnl_pct: float
    max_drawdown: float
    max_drawdown_pct: float
    avg_win: float
    avg_loss: float
    profit_factor: float
    sharpe_ratio: float
    best_trade: float
    worst_trade: float
    avg_holding_time: str
    trades: list[Trade] = field(default_factory=list)
    equity_curve: list[float] = field(default_factory=list)


class Backtester:
    """백테스트 엔진"""

    def __init__(self, symbol: str, use_llm: bool = False):
        self.symbol = symbol
        self.use_llm = use_llm
        self.rule_engine = RuleEngine()
        self.risk_manager = RiskManager()
        self.llm_analyst = LLMAnalyst() if use_llm else None

        self.exchange = ccxt.binance({
            "enableRateLimit": True,
            "options": {"defaultType": "future"},
        })
        self.exchange.load_markets()

        # 선물 심볼로 변환 (예: BTC/USDT → BTC/USDT:USDT, PEPE/USDT → 1000PEPE/USDT:USDT)
        self.symbol = self._resolve_futures_symbol(symbol)

    def _resolve_futures_symbol(self, symbol: str) -> str:
        """입력 심볼을 바이낸스 선물 심볼로 변환"""
        base = symbol.split("/")[0]

        # 후보 심볼 목록 (우선순위 순)
        candidates = [
            f"{base}/USDT:USDT",          # BTC/USDT:USDT
            f"1000{base}/USDT:USDT",      # 1000PEPE/USDT:USDT
            symbol,                        # 원본 그대로
        ]

        for c in candidates:
            if c in self.exchange.markets:
                if c != symbol:
                    logger.info(f"선물 심볼 변환: {symbol} → {c}")
                return c

        # 못 찾으면 관련 심볼 안내
        related = [s for s in self.exchange.markets if base in s and ":USDT" in s]
        raise ValueError(
            f"선물 심볼을 찾을 수 없음: {symbol}\n"
            f"관련 선물 심볼: {related[:5]}"
        )

        self.trades: list[Trade] = []
        self.equity_curve: list[float] = []
        self.current_trade: Trade | None = None

    def fetch_historical_data(
        self, timeframe: str = "5m", days: int = 30
    ) -> pd.DataFrame:
        """과거 캔들 데이터 수집"""
        logger.info(f"{self.symbol} 과거 데이터 수집 중 ({days}일, {timeframe})...")

        all_candles = []
        since = self.exchange.parse8601(
            (datetime.now(tz=None) - timedelta(days=days)).isoformat()
        )

        while True:
            candles = self.exchange.fetch_ohlcv(
                self.symbol, timeframe, since=since, limit=1000
            )
            if not candles:
                break
            all_candles.extend(candles)
            since = candles[-1][0] + 1

            if len(candles) < 1000:
                break

        df = pd.DataFrame(
            all_candles, columns=["timestamp", "open", "high", "low", "close", "volume"]
        )
        df["timestamp"] = pd.to_datetime(df["timestamp"], unit="ms")
        df = df.drop_duplicates(subset="timestamp").reset_index(drop=True)

        logger.info(f"수집 완료: {len(df)}개 캔들 ({df['timestamp'].iloc[0]} ~ {df['timestamp'].iloc[-1]})")
        return df

    def _simulate_position(
        self, trade: Trade, candle_high: float, candle_low: float
    ) -> bool:
        """캔들 내에서 SL/TP 체크 → 포지션 종료 여부"""
        if trade.side == "long":
            # 손절 먼저 체크 (최악의 시나리오 우선)
            if candle_low <= trade.stop_loss:
                trade.exit_price = trade.stop_loss
                trade.result = "loss"
                return True
            # 익절
            if candle_high >= trade.take_profit:
                trade.exit_price = trade.take_profit
                trade.result = "win"
                return True
        else:  # short
            if candle_high >= trade.stop_loss:
                trade.exit_price = trade.stop_loss
                trade.result = "loss"
                return True
            if candle_low <= trade.take_profit:
                trade.exit_price = trade.take_profit
                trade.result = "win"
                return True

        return False

    def _calculate_pnl(self, trade: Trade) -> float:
        """PnL 계산"""
        if trade.side == "long":
            pnl_pct = (trade.exit_price - trade.entry_price) / trade.entry_price
        else:
            pnl_pct = (trade.entry_price - trade.exit_price) / trade.entry_price

        pnl_pct *= trade.leverage
        trade.pnl_pct = pnl_pct
        trade.pnl = trade.position_size * pnl_pct
        return trade.pnl

    async def run(
        self, timeframe: str = "5m", days: int = 30, lookback: int = 100
    ) -> BacktestResult:
        """백테스트 실행"""
        df = self.fetch_historical_data(timeframe, days)

        if len(df) < lookback:
            raise ValueError(f"데이터 부족: {len(df)}개 (최소 {lookback}개 필요)")

        self.risk_manager = RiskManager()
        self.trades = []
        self.equity_curve = [Config.INITIAL_BALANCE]
        self.current_trade = None

        context = MarketContext(symbol=self.symbol, current_state=MarketState.IDLE)
        holding_candles = 0  # 현재 포지션 보유 캔들 수

        total = len(df) - lookback
        logger.info(f"백테스트 시작: {total}개 캔들 시뮬레이션")

        for i in range(lookback, len(df)):
            window = df.iloc[i - lookback : i].copy()
            current_candle = df.iloc[i]
            current_time = current_candle["timestamp"]

            # 포지션 있으면 SL/TP 체크
            if self.current_trade:
                holding_candles += 1

                # 최대 보유시간 초과 → 시장가 강제 청산
                if holding_candles >= Config.MAX_HOLDING_CANDLES:
                    self.current_trade.exit_time = current_time
                    self.current_trade.exit_price = current_candle["close"]
                    if self.current_trade.side == "long":
                        is_win = self.current_trade.exit_price > self.current_trade.entry_price
                    else:
                        is_win = self.current_trade.exit_price < self.current_trade.entry_price
                    self.current_trade.result = "win" if is_win else "loss"
                    pnl = self._calculate_pnl(self.current_trade)
                    self.risk_manager.record_trade(self.current_trade.result, pnl)
                    self.trades.append(self.current_trade)
                    self.current_trade = None
                    holding_candles = 0
                    self.equity_curve.append(self.risk_manager.balance)
                    continue

                closed = self._simulate_position(
                    self.current_trade,
                    current_candle["high"],
                    current_candle["low"],
                )
                if closed:
                    self.current_trade.exit_time = current_time
                    pnl = self._calculate_pnl(self.current_trade)
                    result_str = self.current_trade.result
                    self.risk_manager.record_trade(result_str, pnl)
                    self.trades.append(self.current_trade)
                    self.current_trade = None
                    holding_candles = 0

                self.equity_curve.append(self.risk_manager.balance)
                continue

            # 지표 계산
            try:
                indicators = calculate_indicators(window)
            except Exception:
                self.equity_curve.append(self.risk_manager.balance)
                continue

            # 컨텍스트 업데이트
            context.price = indicators.price
            context.rsi = indicators.rsi
            context.macd_histogram = indicators.macd_histogram
            context.bb_pct = indicators.bb_pct
            context.volume_ratio = indicators.volume_ratio
            context.atr = indicators.atr

            # 상태 전이
            new_state = self.rule_engine.determine_state(indicators, context)
            if new_state != context.current_state:
                context.previous_state = context.current_state
                context.current_state = new_state

            # 룰 평가
            signal = self.rule_engine.evaluate(indicators, context)

            # LLM 분석 (선택사항 - 느리고 비용 발생)
            action = signal.action
            confidence = signal.confidence

            if self.use_llm and 0.5 < signal.confidence < 0.9:
                try:
                    llm_result = await self.llm_analyst.analyze(
                        indicators, context,
                        signal.action, signal.confidence, signal.reason,
                    )
                    # 룰 + LLM 합의
                    if llm_result.action == signal.action:
                        confidence = min((signal.confidence * 0.4 + llm_result.confidence * 0.6) * 1.1, 1.0)
                        action = signal.action
                    else:
                        action = "hold"
                        confidence = 0.0
                except Exception:
                    pass

            # 거래 가능 여부
            can_trade, _ = self.risk_manager.can_trade()
            if not can_trade or action == "hold":
                self.equity_curve.append(self.risk_manager.balance)
                continue

            # Phase별 최소 확신도
            phase_cfg = self.risk_manager.get_phase_config()
            if confidence < phase_cfg["min_confidence"]:
                self.equity_curve.append(self.risk_manager.balance)
                continue

            # 포지션 생성
            position_size = self.risk_manager.calculate_position_size(confidence)
            if position_size <= 0:
                self.equity_curve.append(self.risk_manager.balance)
                continue

            leverage = self.risk_manager.get_leverage(confidence)
            entry_price = current_candle["close"]
            sl = self.risk_manager.calculate_stop_loss(entry_price, action)
            tp = self.risk_manager.calculate_take_profit(entry_price, action)

            if not self.risk_manager.validate_risk_reward(entry_price, sl, tp):
                self.equity_curve.append(self.risk_manager.balance)
                continue

            self.current_trade = Trade(
                entry_time=current_time,
                symbol=self.symbol,
                side=action,
                entry_price=entry_price,
                stop_loss=sl,
                take_profit=tp,
                position_size=position_size,
                leverage=leverage,
                reason=signal.reason,
                confidence=confidence,
            )
            holding_candles = 0

            self.equity_curve.append(self.risk_manager.balance)

            # 진행 상황 출력
            if (i - lookback) % 500 == 0:
                pct = (i - lookback) / total * 100
                logger.info(
                    f"진행: {pct:.0f}% | 잔고: ${self.risk_manager.balance:.2f} | "
                    f"거래: {len(self.trades)}건"
                )

        # 미종료 포지션 강제 종료
        if self.current_trade:
            self.current_trade.exit_time = df.iloc[-1]["timestamp"]
            self.current_trade.exit_price = df.iloc[-1]["close"]
            self.current_trade.result = (
                "win" if (
                    (self.current_trade.side == "long" and self.current_trade.exit_price > self.current_trade.entry_price)
                    or (self.current_trade.side == "short" and self.current_trade.exit_price < self.current_trade.entry_price)
                ) else "loss"
            )
            self._calculate_pnl(self.current_trade)
            self.risk_manager.record_trade(self.current_trade.result, self.current_trade.pnl)
            self.trades.append(self.current_trade)

        return self._generate_result(df, days, timeframe)

    def _generate_result(self, df: pd.DataFrame, days: int, timeframe: str) -> BacktestResult:
        """결과 통계 생성"""
        wins = [t for t in self.trades if t.result == "win"]
        losses = [t for t in self.trades if t.result == "loss"]

        total_trades = len(self.trades)
        win_count = len(wins)
        loss_count = len(losses)
        win_rate = win_count / total_trades if total_trades > 0 else 0

        total_pnl = sum(t.pnl for t in self.trades)
        avg_win = np.mean([t.pnl for t in wins]) if wins else 0
        avg_loss = np.mean([t.pnl for t in losses]) if losses else 0

        gross_profit = sum(t.pnl for t in wins)
        gross_loss = abs(sum(t.pnl for t in losses))
        profit_factor = gross_profit / gross_loss if gross_loss > 0 else float("inf")

        # 최대 낙폭 (Max Drawdown)
        equity = np.array(self.equity_curve)
        peak = np.maximum.accumulate(equity)
        drawdown = equity - peak
        max_dd = abs(drawdown.min())
        max_dd_pct = max_dd / peak[np.argmin(drawdown)] if peak[np.argmin(drawdown)] > 0 else 0

        # 샤프 비율
        if len(self.trades) > 1:
            returns = [t.pnl_pct for t in self.trades]
            sharpe = np.mean(returns) / np.std(returns) * np.sqrt(252) if np.std(returns) > 0 else 0
        else:
            sharpe = 0

        # 평균 보유 시간
        holding_times = []
        for t in self.trades:
            if t.exit_time and t.entry_time:
                holding_times.append((t.exit_time - t.entry_time).total_seconds())
        avg_hold = str(timedelta(seconds=int(np.mean(holding_times)))) if holding_times else "N/A"

        return BacktestResult(
            symbol=self.symbol,
            period=f"{days}일 ({timeframe})",
            initial_balance=Config.INITIAL_BALANCE,
            final_balance=self.risk_manager.balance,
            total_trades=total_trades,
            wins=win_count,
            losses=loss_count,
            win_rate=win_rate,
            total_pnl=total_pnl,
            total_pnl_pct=(self.risk_manager.balance - Config.INITIAL_BALANCE) / Config.INITIAL_BALANCE * 100,
            max_drawdown=max_dd,
            max_drawdown_pct=max_dd_pct * 100,
            avg_win=avg_win,
            avg_loss=avg_loss,
            profit_factor=profit_factor,
            sharpe_ratio=sharpe,
            best_trade=max((t.pnl for t in self.trades), default=0),
            worst_trade=min((t.pnl for t in self.trades), default=0),
            avg_holding_time=avg_hold,
            trades=self.trades,
            equity_curve=self.equity_curve,
        )


def print_result(r: BacktestResult):
    """결과 출력"""
    print(f"""
{'='*60}
  백테스트 결과: {r.symbol} ({r.period})
{'='*60}

  초기 자금:      ${r.initial_balance:.2f}
  최종 자금:      ${r.final_balance:.2f}
  총 수익:        ${r.total_pnl:+.2f} ({r.total_pnl_pct:+.1f}%)

  총 거래:        {r.total_trades}건
  승률:           {r.win_rate*100:.1f}% ({r.wins}W / {r.losses}L)
  평균 수익:      ${r.avg_win:+.2f}
  평균 손실:      ${r.avg_loss:+.2f}
  Profit Factor:  {r.profit_factor:.2f}

  최대 낙폭:      ${r.max_drawdown:.2f} ({r.max_drawdown_pct:.1f}%)
  Sharpe Ratio:   {r.sharpe_ratio:.2f}
  최고 거래:      ${r.best_trade:+.2f}
  최악 거래:      ${r.worst_trade:+.2f}
  평균 보유시간:  {r.avg_holding_time}
{'='*60}
""")

    # 최근 거래 내역
    if r.trades:
        print("  최근 거래 내역 (최대 10건):")
        print(f"  {'시간':<20} {'방향':<6} {'진입가':<12} {'청산가':<12} {'PnL':<10} {'결과'}")
        print(f"  {'-'*72}")
        for t in r.trades[-10:]:
            print(
                f"  {str(t.entry_time):<20} {t.side:<6} "
                f"{t.entry_price:<12.4f} {t.exit_price:<12.4f} "
                f"${t.pnl:<+9.2f} {t.result}"
            )
        print()


def save_equity_curve(r: BacktestResult, filepath: str = "backtest_equity.csv"):
    """자산 곡선 CSV 저장"""
    df = pd.DataFrame({"equity": r.equity_curve})
    df.to_csv(filepath, index=True)
    logger.info(f"자산 곡선 저장: {filepath}")


def save_trades(r: BacktestResult, filepath: str = "backtest_trades.csv"):
    """거래 내역 CSV 저장"""
    records = []
    for t in r.trades:
        records.append({
            "entry_time": t.entry_time,
            "exit_time": t.exit_time,
            "side": t.side,
            "entry_price": t.entry_price,
            "exit_price": t.exit_price,
            "sl": t.stop_loss,
            "tp": t.take_profit,
            "size": t.position_size,
            "leverage": t.leverage,
            "pnl": t.pnl,
            "pnl_pct": t.pnl_pct,
            "result": t.result,
            "confidence": t.confidence,
            "reason": t.reason,
        })
    df = pd.DataFrame(records)
    df.to_csv(filepath, index=False)
    logger.info(f"거래 내역 저장: {filepath}")


async def main():
    parser = argparse.ArgumentParser(description="코인봇 백테스트")
    parser.add_argument("--symbol", default="BTC/USDT", help="심볼 (기본: BTC/USDT)")
    parser.add_argument("--days", type=int, default=30, help="기간 (일, 기본: 30)")
    parser.add_argument("--timeframe", default="5m", help="타임프레임 (기본: 5m)")
    parser.add_argument("--llm", action="store_true", help="LLM 분석 포함 (느림, 비용 발생)")
    parser.add_argument("--all-symbols", action="store_true", help="모든 감시 심볼 백테스트")
    parser.add_argument("--save", action="store_true", help="결과 CSV 저장")
    args = parser.parse_args()

    symbols = Config.WATCH_SYMBOLS if args.all_symbols else [args.symbol]

    for symbol in symbols:
        print(f"\n>>> {symbol} 백테스트 시작 ({'LLM 포함' if args.llm else '룰 베이스만'})")

        bt = Backtester(symbol, use_llm=args.llm)
        result = await bt.run(
            timeframe=args.timeframe,
            days=args.days,
        )

        print_result(result)

        if args.save:
            safe_name = symbol.replace("/", "_")
            save_equity_curve(result, f"backtest_equity_{safe_name}.csv")
            save_trades(result, f"backtest_trades_{safe_name}.csv")


if __name__ == "__main__":
    asyncio.run(main())
