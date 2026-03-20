"""LangGraph 기반 트레이딩 오케스트레이션 그래프"""

from typing import TypedDict, Annotated, Literal
from langgraph.graph import StateGraph, END
from state_graph.states import (
    MarketState,
    MarketContext,
    is_valid_transition,
    get_possible_transitions,
)
from indicators.technical import IndicatorResult, calculate_indicators
from rules.engine import RuleEngine, RuleSignal
from risk.manager import RiskManager
from llm.analyst import LLMAnalyst, LLMAnalysis
from exchange.binance_client import BinanceClient
from signals.trump_monitor import TrumpMonitor
from utils.logger import logger, log_state_transition, log_trade
import pandas as pd


class TradingState(TypedDict):
    """LangGraph 상태 정의"""
    symbol: str
    ohlcv: pd.DataFrame
    indicators: IndicatorResult | None
    market_context: MarketContext
    rule_signal: RuleSignal | None
    llm_analysis: LLMAnalysis | None
    final_action: str  # "long", "short", "hold"
    final_confidence: float
    executed: bool
    error: str | None


# 공유 인스턴스
rule_engine = RuleEngine()
risk_manager = RiskManager()
llm_analyst = LLMAnalyst()
exchange = BinanceClient()
trump_monitor = TrumpMonitor()


# === 노드 함수들 ===

async def fetch_data_node(state: TradingState) -> TradingState:
    """데이터 수집 노드"""
    symbol = state["symbol"]
    try:
        ohlcv = await exchange.get_ohlcv(symbol, "5m", 100)
        funding_rate = await exchange.get_funding_rate(symbol)

        ctx = state["market_context"]
        ctx.symbol = symbol
        ctx.funding_rate = funding_rate

        state["ohlcv"] = ohlcv
        state["market_context"] = ctx
        logger.info(f"[DATA] {symbol} 데이터 수집 완료 (candles: {len(ohlcv)})")
    except Exception as e:
        state["error"] = f"데이터 수집 실패: {e}"
        logger.error(state["error"])
    return state


async def calculate_indicators_node(state: TradingState) -> TradingState:
    """지표 계산 노드"""
    if state.get("error"):
        return state

    try:
        indicators = calculate_indicators(state["ohlcv"])
        state["indicators"] = indicators

        # 컨텍스트 업데이트
        ctx = state["market_context"]
        ctx.price = indicators.price
        ctx.rsi = indicators.rsi
        ctx.macd_histogram = indicators.macd_histogram
        ctx.bb_pct = indicators.bb_pct
        ctx.volume_ratio = indicators.volume_ratio
        ctx.atr = indicators.atr

        # EMA 추세 판단
        if indicators.ema_9 > indicators.ema_21 > indicators.ema_50:
            ctx.ema_trend = "bullish"
        elif indicators.ema_9 < indicators.ema_21 < indicators.ema_50:
            ctx.ema_trend = "bearish"
        else:
            ctx.ema_trend = "neutral"

        state["market_context"] = ctx
        logger.info(
            f"[IND] RSI:{indicators.rsi:.1f} MACD:{indicators.macd_histogram:.4f} "
            f"BB%:{indicators.bb_pct:.3f} Vol:{indicators.volume_ratio:.1f}x"
        )
    except Exception as e:
        state["error"] = f"지표 계산 실패: {e}"
        logger.error(state["error"])
    return state


async def social_analysis_node(state: TradingState) -> TradingState:
    """소셜/뉴스 감성 분석 노드"""
    if state.get("error"):
        return state

    try:
        sentiment, summary = await trump_monitor.get_market_sentiment()
        ctx = state["market_context"]
        ctx.trump_sentiment = sentiment
        state["market_context"] = ctx
    except Exception as e:
        logger.debug(f"소셜 분석 스킵: {e}")
    return state


async def rule_engine_node(state: TradingState) -> TradingState:
    """룰 베이스 판단 노드"""
    if state.get("error") or not state.get("indicators"):
        return state

    ctx = state["market_context"]

    # 상태 전이 결정
    new_state = rule_engine.determine_state(state["indicators"], ctx)
    if new_state != ctx.current_state:
        log_state_transition(ctx.current_state.value, new_state.value, "rule_engine")
        ctx.previous_state = ctx.current_state
        ctx.current_state = new_state
        ctx.state_history.append(new_state.value)

    # 룰 시그널 평가
    signal = rule_engine.evaluate(state["indicators"], ctx)
    state["rule_signal"] = signal
    state["market_context"] = ctx

    return state


async def llm_analysis_node(state: TradingState) -> TradingState:
    """LLM 분석 노드 - 룰 베이스가 불확실할 때만 호출"""
    if state.get("error") or not state.get("indicators"):
        return state

    rule = state.get("rule_signal")
    if not rule:
        return state

    analysis = await llm_analyst.analyze(
        indicators=state["indicators"],
        context=state["market_context"],
        rule_action=rule.action,
        rule_confidence=rule.confidence,
        rule_reason=rule.reason,
    )
    state["llm_analysis"] = analysis
    return state


async def decision_node(state: TradingState) -> TradingState:
    """최종 매매 결정 노드 - 룰 + LLM 종합"""
    if state.get("error"):
        state["final_action"] = "hold"
        state["final_confidence"] = 0.0
        return state

    rule = state.get("rule_signal")
    llm = state.get("llm_analysis")
    ctx = state["market_context"]

    # 리스크 체크
    can_trade, reason = risk_manager.can_trade()
    if not can_trade:
        logger.info(f"[DECISION] 거래 불가: {reason}")
        state["final_action"] = "hold"
        state["final_confidence"] = 0.0
        return state

    # 룰 확신도가 0.9 이상이면 룰만으로 결정
    if rule and rule.confidence >= 0.9:
        state["final_action"] = rule.action
        state["final_confidence"] = rule.confidence
        logger.info(f"[DECISION] 룰 단독 결정: {rule.action} ({rule.confidence:.2f})")
        return state

    # 룰 + LLM 종합 판단
    if rule and llm:
        # 둘 다 같은 방향이면 확신도 상승
        if rule.action == llm.action and rule.action != "hold":
            combined_conf = (rule.confidence * 0.4 + llm.confidence * 0.6)
            state["final_action"] = rule.action
            state["final_confidence"] = min(combined_conf * 1.1, 1.0)
            logger.info(
                f"[DECISION] 룰+LLM 합의: {rule.action} ({state['final_confidence']:.2f})"
            )
        # 방향이 다르면 보수적으로 hold
        elif rule.action != llm.action:
            state["final_action"] = "hold"
            state["final_confidence"] = 0.0
            logger.info("[DECISION] 룰/LLM 불일치 → hold")
        else:
            state["final_action"] = llm.action
            state["final_confidence"] = llm.confidence
    elif rule:
        state["final_action"] = rule.action
        state["final_confidence"] = rule.confidence
    else:
        state["final_action"] = "hold"
        state["final_confidence"] = 0.0

    # Phase별 최소 확신도 체크
    phase_cfg = risk_manager.get_phase_config()
    if state["final_confidence"] < phase_cfg["min_confidence"]:
        logger.info(
            f"[DECISION] 확신도 미달: {state['final_confidence']:.2f} < "
            f"{phase_cfg['min_confidence']} → hold"
        )
        state["final_action"] = "hold"
        state["final_confidence"] = 0.0

    return state


async def execute_trade_node(state: TradingState) -> TradingState:
    """매매 실행 노드"""
    action = state["final_action"]
    confidence = state["final_confidence"]
    symbol = state["symbol"]
    ctx = state["market_context"]

    if action == "hold":
        state["executed"] = False
        return state

    # 포지션 크기 계산
    position_size = risk_manager.calculate_position_size(confidence)
    if position_size <= 0:
        state["executed"] = False
        return state

    leverage = risk_manager.get_leverage(confidence)
    entry_price = ctx.price

    # 손절/익절 계산
    sl = risk_manager.calculate_stop_loss(entry_price, action)
    tp = risk_manager.calculate_take_profit(entry_price, action)

    # 손익비 검증
    if not risk_manager.validate_risk_reward(entry_price, sl, tp):
        logger.warning("[EXEC] 손익비 미달 → 매매 취소")
        state["executed"] = False
        return state

    # 레버리지 기준 수량 계산
    notional = position_size * leverage
    amount = notional / entry_price

    try:
        if action == "long":
            await exchange.set_leverage(symbol, leverage)
            order = await exchange.open_long(symbol, amount, sl, tp)
        else:
            await exchange.set_leverage(symbol, leverage)
            order = await exchange.open_short(symbol, amount, sl, tp)

        log_trade(
            action=action.upper(),
            symbol=symbol,
            price=entry_price,
            amount=amount,
            reason=ctx.reason or state.get("llm_analysis", {}).get("reason", ""),
        )

        # 상태 전이: 포지션 진입
        new_state = MarketState.LONG_ENTRY if action == "long" else MarketState.SHORT_ENTRY
        if is_valid_transition(ctx.current_state, new_state):
            log_state_transition(ctx.current_state.value, new_state.value, "trade_executed")
            ctx.previous_state = ctx.current_state
            ctx.current_state = new_state

        state["executed"] = True
        state["market_context"] = ctx

        logger.info(
            f"[EXEC] {action.upper()} {symbol} | 크기: ${position_size:.2f} | "
            f"레버: {leverage}x | SL: {sl:.4f} | TP: {tp:.4f}"
        )

    except Exception as e:
        state["error"] = f"매매 실행 실패: {e}"
        state["executed"] = False
        logger.error(state["error"])

    return state


# === 라우팅 함수 ===

def should_call_llm(state: TradingState) -> Literal["llm_analysis", "decision"]:
    """룰 확신도에 따라 LLM 호출 여부 결정"""
    rule = state.get("rule_signal")
    if rule and rule.confidence >= 0.9:
        # 룰 확신도 높으면 LLM 스킵
        return "decision"
    # 애매한 상황은 LLM에게 위임
    return "llm_analysis"


def should_execute(state: TradingState) -> Literal["execute", "end"]:
    """매매 실행 여부 결정"""
    if state["final_action"] != "hold" and state["final_confidence"] > 0:
        return "execute"
    return "end"


def build_trading_graph() -> StateGraph:
    """트레이딩 워크플로우 그래프 구성"""

    workflow = StateGraph(TradingState)

    # 노드 추가
    workflow.add_node("fetch_data", fetch_data_node)
    workflow.add_node("calculate_indicators", calculate_indicators_node)
    workflow.add_node("social_analysis", social_analysis_node)
    workflow.add_node("rule_engine", rule_engine_node)
    workflow.add_node("llm_analysis", llm_analysis_node)
    workflow.add_node("decision", decision_node)
    workflow.add_node("execute", execute_trade_node)

    # 엣지 연결
    workflow.set_entry_point("fetch_data")
    workflow.add_edge("fetch_data", "calculate_indicators")
    workflow.add_edge("calculate_indicators", "social_analysis")
    workflow.add_edge("social_analysis", "rule_engine")

    # 조건부 분기: 룰 확신도에 따라 LLM 호출 여부
    workflow.add_conditional_edges(
        "rule_engine",
        should_call_llm,
        {"llm_analysis": "llm_analysis", "decision": "decision"},
    )
    workflow.add_edge("llm_analysis", "decision")

    # 조건부 분기: 매매 실행 여부
    workflow.add_conditional_edges(
        "decision",
        should_execute,
        {"execute": "execute", "end": END},
    )
    workflow.add_edge("execute", END)

    return workflow.compile()
