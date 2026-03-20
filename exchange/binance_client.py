import ccxt
import pandas as pd
from typing import Optional
from config import Config
from utils.logger import logger


class BinanceClient:
    """바이낸스 선물 거래소 클라이언트"""

    def __init__(self):
        self.exchange = ccxt.binance({
            "apiKey": Config.BINANCE_API_KEY,
            "secret": Config.BINANCE_SECRET_KEY,
            "options": {"defaultType": "future"},
            "enableRateLimit": True,
        })

        if Config.TESTNET:
            self.exchange.set_sandbox_mode(True)
            logger.info("바이낸스 테스트넷 모드로 연결")
        else:
            logger.warning("바이낸스 실거래 모드로 연결!")

    async def get_balance(self) -> float:
        """USDT 잔고 조회"""
        balance = self.exchange.fetch_balance()
        return float(balance["USDT"]["free"])

    async def get_ohlcv(
        self, symbol: str, timeframe: str = "5m", limit: int = 100
    ) -> pd.DataFrame:
        """캔들 데이터 조회"""
        ohlcv = self.exchange.fetch_ohlcv(symbol, timeframe, limit=limit)
        df = pd.DataFrame(ohlcv, columns=["timestamp", "open", "high", "low", "close", "volume"])
        df["timestamp"] = pd.to_datetime(df["timestamp"], unit="ms")
        return df

    async def get_ticker(self, symbol: str) -> dict:
        """현재가 조회"""
        return self.exchange.fetch_ticker(symbol)

    async def get_orderbook(self, symbol: str, limit: int = 20) -> dict:
        """오더북 조회"""
        return self.exchange.fetch_order_book(symbol, limit=limit)

    async def get_funding_rate(self, symbol: str) -> float:
        """펀딩비 조회"""
        funding = self.exchange.fetch_funding_rate(symbol)
        return float(funding["fundingRate"])

    async def get_open_interest(self, symbol: str) -> float:
        """미결제약정 조회"""
        oi = self.exchange.fetch_open_interest(symbol)
        return float(oi["openInterestAmount"])

    async def set_leverage(self, symbol: str, leverage: int):
        """레버리지 설정"""
        self.exchange.set_leverage(leverage, symbol)
        logger.info(f"{symbol} 레버리지 {leverage}x 설정")

    async def open_long(
        self, symbol: str, amount: float, stop_loss: float, take_profit: float
    ) -> dict:
        """롱 포지션 진입"""
        await self.set_leverage(symbol, Config.MAX_LEVERAGE)

        order = self.exchange.create_market_buy_order(symbol, amount)
        logger.info(f"롱 진입: {symbol} | 수량: {amount}")

        # 손절 주문
        self.exchange.create_order(
            symbol, "stop_market", "sell", amount,
            params={"stopPrice": stop_loss, "closePosition": True},
        )
        # 익절 주문
        self.exchange.create_order(
            symbol, "take_profit_market", "sell", amount,
            params={"stopPrice": take_profit, "closePosition": True},
        )

        logger.info(f"SL: {stop_loss:.4f} | TP: {take_profit:.4f}")
        return order

    async def open_short(
        self, symbol: str, amount: float, stop_loss: float, take_profit: float
    ) -> dict:
        """숏 포지션 진입"""
        await self.set_leverage(symbol, Config.MAX_LEVERAGE)

        order = self.exchange.create_market_sell_order(symbol, amount)
        logger.info(f"숏 진입: {symbol} | 수량: {amount}")

        # 손절 주문
        self.exchange.create_order(
            symbol, "stop_market", "buy", amount,
            params={"stopPrice": stop_loss, "closePosition": True},
        )
        # 익절 주문
        self.exchange.create_order(
            symbol, "take_profit_market", "buy", amount,
            params={"stopPrice": take_profit, "closePosition": True},
        )

        logger.info(f"SL: {stop_loss:.4f} | TP: {take_profit:.4f}")
        return order

    async def close_position(self, symbol: str) -> Optional[dict]:
        """포지션 종료"""
        positions = self.exchange.fetch_positions([symbol])
        for pos in positions:
            if float(pos["contracts"]) > 0:
                side = "sell" if pos["side"] == "long" else "buy"
                order = self.exchange.create_market_order(
                    symbol, side, float(pos["contracts"]),
                    params={"reduceOnly": True},
                )
                logger.info(f"포지션 종료: {symbol}")
                return order
        return None

    async def get_positions(self) -> list:
        """현재 열린 포지션 조회"""
        positions = self.exchange.fetch_positions()
        return [p for p in positions if float(p["contracts"]) > 0]
