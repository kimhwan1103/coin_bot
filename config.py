import os
from dotenv import load_dotenv

load_dotenv()


class Config:
    # Binance
    BINANCE_API_KEY = os.getenv("BINANCE_API_KEY", "")
    BINANCE_SECRET_KEY = os.getenv("BINANCE_SECRET_KEY", "")
    TESTNET = os.getenv("TESTNET", "true").lower() == "true"

    # Groq
    GROQ_API_KEY = os.getenv("GROQ_API_KEY", "")
    GROQ_MODEL_MAIN = "llama-3.3-70b-versatile"  # 매매 판단용 (정확도 우선)
    GROQ_MODEL_LIGHT = "llama-3.1-8b-instant"     # 감성 분석용 (비용 절약)

    # Trading
    INITIAL_BALANCE = float(os.getenv("INITIAL_BALANCE", "10"))
    MAX_LEVERAGE = int(os.getenv("MAX_LEVERAGE", "20"))

    # 감시할 USDT 페어 목록 (백테스트에서 성과 좋은 심볼 위주)
    WATCH_SYMBOLS = [
        "ARB/USDT",       # 1차 백테스트 유일한 수익 심볼
        "PEPE/USDT",      # 승률 57%, 소손실
        "SOL/USDT",       # 승률 50%, 변동성 좋음
        "DOGE/USDT",      # 승률 50%, 밈코인 변동성
        "XRP/USDT",       # 변동성 중간
        "BTC/USDT",       # 기축 참조용
    ]

    # 타임프레임
    TIMEFRAMES = ["1m", "5m", "15m"]

    # ===== $10 시드 고배율 전략 =====
    # 핵심: 작은 SL로 리스크 제한 + 고배율로 수익 극대화
    # 실질 리스크 = 포지션비율 × SL% (레버리지 무관)
    # Phase 1: 50% × 1.5% = 0.75% 계좌 리스크 per trade

    PHASE_CONFIG = {
        1: {  # $0 ~ $30 (초공격 - $10 시드)
            "max_position_ratio": 0.5,       # 잔고의 50%까지 투입
            "max_leverage": 20,              # 20배 레버리지
            "stop_loss_pct": 0.012,          # 1.2% 타이트 손절
            "take_profit_pct": 0.03,         # 3% 익절 (R:R = 2.5:1)
            "max_daily_trades": 12,          # 충분한 거래 기회
            "max_consecutive_losses": 5,     # 쿨다운 완화
            "min_confidence": 0.60,          # 진입 기회 최대한 확보
        },
        2: {  # $30 ~ $100 (공격)
            "max_position_ratio": 0.35,
            "max_leverage": 15,
            "stop_loss_pct": 0.01,           # 1%
            "take_profit_pct": 0.025,        # 2.5%
            "max_daily_trades": 15,
            "max_consecutive_losses": 4,
            "min_confidence": 0.60,
        },
        3: {  # $100+ (중간)
            "max_position_ratio": 0.2,
            "max_leverage": 10,
            "stop_loss_pct": 0.008,          # 0.8%
            "take_profit_pct": 0.02,         # 2%
            "max_daily_trades": 20,
            "max_consecutive_losses": 5,
            "min_confidence": 0.55,
        },
    }

    # 최소 잔고 보호 ($2 이하면 거래 중단)
    MIN_BALANCE = 2.0
    # 최소 손익비
    MIN_RISK_REWARD_RATIO = 2.0
    # 최대 포지션 보유 시간 (5m x 72 = 6시간, 단타에 맞게 축소)
    MAX_HOLDING_CANDLES = 72
