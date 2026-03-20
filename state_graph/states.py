from enum import Enum
from dataclasses import dataclass, field
from typing import Optional


class MarketState(str, Enum):
    """시장 상태 노드 정의"""
    IDLE = "idle"                           # 대기 (포지션 없음)
    OVERSOLD = "oversold"                   # 과매도
    OVERBOUGHT = "overbought"              # 과매수
    BOUNCE_ATTEMPT = "bounce_attempt"       # 반등 시도
    BOUNCE_FAILED = "bounce_failed"         # 반등 실패
    TREND_REVERSAL = "trend_reversal"       # 추세 전환
    UPTREND = "uptrend"                     # 상승 추세
    DOWNTREND = "downtrend"                 # 하락 추세
    BREAKOUT_UP = "breakout_up"            # 상방 돌파
    BREAKOUT_DOWN = "breakout_down"        # 하방 돌파
    CONSOLIDATION = "consolidation"         # 횡보/박스권
    VOLUME_SPIKE = "volume_spike"           # 거래량 급증
    TRUMP_EVENT = "trump_event"            # 트럼프 이벤트 감지
    LONG_ENTRY = "long_entry"              # 롱 진입
    SHORT_ENTRY = "short_entry"            # 숏 진입
    IN_POSITION = "in_position"            # 포지션 보유 중
    TAKE_PROFIT = "take_profit"            # 익절
    STOP_LOSS = "stop_loss"                # 손절
    COOLDOWN = "cooldown"                   # 쿨다운 (연속 손절 후)


# 허용된 상태 전이 정의 (방향성 그래프의 엣지)
VALID_TRANSITIONS: dict[MarketState, list[MarketState]] = {
    MarketState.IDLE: [
        MarketState.OVERSOLD,
        MarketState.OVERBOUGHT,
        MarketState.UPTREND,
        MarketState.DOWNTREND,
        MarketState.CONSOLIDATION,
        MarketState.VOLUME_SPIKE,
        MarketState.TRUMP_EVENT,
    ],
    MarketState.OVERSOLD: [
        MarketState.BOUNCE_ATTEMPT,
        MarketState.DOWNTREND,
        MarketState.LONG_ENTRY,
    ],
    MarketState.OVERBOUGHT: [
        MarketState.DOWNTREND,
        MarketState.SHORT_ENTRY,
        MarketState.CONSOLIDATION,
    ],
    MarketState.BOUNCE_ATTEMPT: [
        MarketState.TREND_REVERSAL,
        MarketState.BOUNCE_FAILED,
        MarketState.LONG_ENTRY,
    ],
    MarketState.BOUNCE_FAILED: [
        MarketState.DOWNTREND,
        MarketState.OVERSOLD,
        MarketState.IDLE,
    ],
    MarketState.TREND_REVERSAL: [
        MarketState.UPTREND,
        MarketState.LONG_ENTRY,
        MarketState.SHORT_ENTRY,
    ],
    MarketState.UPTREND: [
        MarketState.OVERBOUGHT,
        MarketState.BREAKOUT_UP,
        MarketState.CONSOLIDATION,
        MarketState.LONG_ENTRY,
    ],
    MarketState.DOWNTREND: [
        MarketState.OVERSOLD,
        MarketState.BREAKOUT_DOWN,
        MarketState.CONSOLIDATION,
        MarketState.SHORT_ENTRY,
    ],
    MarketState.BREAKOUT_UP: [
        MarketState.UPTREND,
        MarketState.LONG_ENTRY,
        MarketState.CONSOLIDATION,
    ],
    MarketState.BREAKOUT_DOWN: [
        MarketState.DOWNTREND,
        MarketState.SHORT_ENTRY,
        MarketState.CONSOLIDATION,
    ],
    MarketState.CONSOLIDATION: [
        MarketState.BREAKOUT_UP,
        MarketState.BREAKOUT_DOWN,
        MarketState.UPTREND,
        MarketState.DOWNTREND,
        MarketState.IDLE,
    ],
    MarketState.VOLUME_SPIKE: [
        MarketState.BREAKOUT_UP,
        MarketState.BREAKOUT_DOWN,
        MarketState.LONG_ENTRY,
        MarketState.SHORT_ENTRY,
        MarketState.IDLE,
    ],
    MarketState.TRUMP_EVENT: [
        MarketState.LONG_ENTRY,
        MarketState.SHORT_ENTRY,
        MarketState.VOLUME_SPIKE,
        MarketState.IDLE,
    ],
    MarketState.LONG_ENTRY: [
        MarketState.IN_POSITION,
    ],
    MarketState.SHORT_ENTRY: [
        MarketState.IN_POSITION,
    ],
    MarketState.IN_POSITION: [
        MarketState.TAKE_PROFIT,
        MarketState.STOP_LOSS,
    ],
    MarketState.TAKE_PROFIT: [
        MarketState.IDLE,
    ],
    MarketState.STOP_LOSS: [
        MarketState.IDLE,
        MarketState.COOLDOWN,
    ],
    MarketState.COOLDOWN: [
        MarketState.IDLE,
    ],
}


@dataclass
class MarketContext:
    """현재 시장 컨텍스트 (그래프의 노드 데이터)"""
    symbol: str = ""
    current_state: MarketState = MarketState.IDLE
    previous_state: Optional[MarketState] = None
    price: float = 0.0
    rsi: float = 50.0
    macd_histogram: float = 0.0
    bb_pct: float = 0.5
    volume_ratio: float = 1.0
    funding_rate: float = 0.0
    atr: float = 0.0
    ema_trend: str = "neutral"  # bullish, bearish, neutral
    trump_sentiment: Optional[float] = None  # -1.0 ~ 1.0
    confidence: float = 0.0
    suggested_action: str = "hold"  # long, short, hold
    reason: str = ""
    state_history: list = field(default_factory=list)


def is_valid_transition(from_state: MarketState, to_state: MarketState) -> bool:
    """상태 전이가 유효한지 검증"""
    if from_state not in VALID_TRANSITIONS:
        return False
    return to_state in VALID_TRANSITIONS[from_state]


def get_possible_transitions(current_state: MarketState) -> list[MarketState]:
    """현재 상태에서 가능한 전이 목록"""
    return VALID_TRANSITIONS.get(current_state, [])
