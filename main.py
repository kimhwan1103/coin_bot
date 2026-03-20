"""
코인 단타 트레이딩 봇
- 바이낸스 선물 + USDT 페어
- LangGraph 기반 상태 머신 + 룰 베이스 + Groq LLM
"""

import asyncio
import signal
import sys
from datetime import datetime

from config import Config
from state_graph.graph import build_trading_graph, risk_manager
from state_graph.states import MarketState, MarketContext
from utils.logger import logger


class TradingBot:
    """메인 트레이딩 봇"""

    def __init__(self):
        self.graph = build_trading_graph()
        self.running = False
        self.contexts: dict[str, MarketContext] = {}
        self.cycle_count = 0

        # 각 심볼별 컨텍스트 초기화
        for symbol in Config.WATCH_SYMBOLS:
            self.contexts[symbol] = MarketContext(
                symbol=symbol,
                current_state=MarketState.IDLE,
            )

    async def run_cycle(self, symbol: str):
        """단일 심볼에 대한 분석-판단-실행 사이클"""
        ctx = self.contexts[symbol]

        initial_state = {
            "symbol": symbol,
            "ohlcv": None,
            "indicators": None,
            "market_context": ctx,
            "rule_signal": None,
            "llm_analysis": None,
            "final_action": "hold",
            "final_confidence": 0.0,
            "executed": False,
            "error": None,
        }

        try:
            result = await self.graph.ainvoke(initial_state)

            # 컨텍스트 업데이트
            self.contexts[symbol] = result["market_context"]

            if result["executed"]:
                logger.info(
                    f"=== {symbol} 매매 실행 완료 | "
                    f"{result['final_action'].upper()} "
                    f"(conf: {result['final_confidence']:.2f}) ==="
                )
            elif result.get("error"):
                logger.error(f"{symbol} 에러: {result['error']}")

        except Exception as e:
            logger.error(f"{symbol} 사이클 실패: {e}")

    async def scan_symbols(self):
        """모든 감시 심볼 순차 스캔"""
        self.cycle_count += 1
        status = risk_manager.get_status()

        logger.info(
            f"\n{'='*50}\n"
            f"[CYCLE #{self.cycle_count}] {datetime.now().strftime('%H:%M:%S')}\n"
            f"잔고: ${status['balance']:.2f} | Phase: {status['phase']} | "
            f"거래: {status['daily_trades']} | 연속손실: {status['consecutive_losses']}\n"
            f"{'='*50}"
        )

        if not status["can_trade"]:
            logger.warning(f"거래 불가: {status['reason']}")
            return

        for symbol in Config.WATCH_SYMBOLS:
            await self.run_cycle(symbol)
            # 심볼 간 딜레이 (API rate limit 방지)
            await asyncio.sleep(2)

    async def start(self):
        """봇 시작"""
        self.running = True

        logger.info(
            f"\n{'#'*50}\n"
            f"  코인 단타 봇 시작\n"
            f"  모드: {'테스트넷' if Config.TESTNET else '실거래'}\n"
            f"  초기 자금: ${Config.INITIAL_BALANCE}\n"
            f"  감시 심볼: {len(Config.WATCH_SYMBOLS)}개\n"
            f"  LLM: Groq ({Config.GROQ_MODEL})\n"
            f"{'#'*50}\n"
        )

        while self.running:
            try:
                await self.scan_symbols()
                # 다음 사이클까지 대기 (30초)
                logger.info("다음 스캔까지 30초 대기...")
                await asyncio.sleep(30)

            except KeyboardInterrupt:
                break
            except Exception as e:
                logger.error(f"메인 루프 에러: {e}")
                await asyncio.sleep(10)

    def stop(self):
        """봇 정지"""
        self.running = False
        logger.info("봇 종료 중...")

        # 최종 리포트
        status = risk_manager.get_status()
        logger.info(
            f"\n{'#'*50}\n"
            f"  최종 리포트\n"
            f"  잔고: ${status['balance']:.2f}\n"
            f"  Phase: {status['phase']}\n"
            f"  총 사이클: {self.cycle_count}\n"
            f"{'#'*50}\n"
        )


def main():
    bot = TradingBot()

    # 시그널 핸들러
    def shutdown(sig, frame):
        bot.stop()
        sys.exit(0)

    signal.signal(signal.SIGINT, shutdown)
    signal.signal(signal.SIGTERM, shutdown)

    asyncio.run(bot.start())


if __name__ == "__main__":
    main()
