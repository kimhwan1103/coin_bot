from dataclasses import dataclass
from typing import Optional
from indicators.technical import IndicatorResult
from state_graph.states import MarketState, MarketContext, is_valid_transition
from utils.logger import logger


@dataclass
class RuleSignal:
    """룰 베이스 시그널"""
    action: str  # "long", "short", "hold", "close"
    confidence: float  # 0.0 ~ 1.0
    reason: str
    suggested_state: Optional[MarketState] = None


class RuleEngine:
    """룰 베이스 엔진 - 단타 최적화"""

    def evaluate(self, indicators: IndicatorResult, context: MarketContext) -> RuleSignal:
        """모든 룰을 평가하여 가장 강한 시그널 반환"""
        signals = []

        # 각 룰 평가
        signals.append(self._rule_rsi_oversold(indicators))
        signals.append(self._rule_rsi_overbought(indicators))
        signals.append(self._rule_rsi_bounce(indicators))
        signals.append(self._rule_volume_spike_breakout(indicators))
        signals.append(self._rule_volume_spike_momentum(indicators))
        signals.append(self._rule_ema_cross(indicators))
        signals.append(self._rule_ema_pullback(indicators))
        signals.append(self._rule_bollinger_squeeze(indicators))
        signals.append(self._rule_bollinger_bounce(indicators))
        signals.append(self._rule_macd_cross(indicators))
        signals.append(self._rule_macd_momentum(indicators))
        signals.append(self._rule_multi_confluence(indicators))
        signals.append(self._rule_funding_rate_extreme(indicators, context))

        # None 제거 후 확신도 기준 정렬
        valid_signals = [s for s in signals if s is not None]

        if not valid_signals:
            return RuleSignal(action="hold", confidence=0.0, reason="룰 매칭 없음")

        best = max(valid_signals, key=lambda s: s.confidence)
        logger.info(f"[RULE] {best.action} | conf: {best.confidence:.2f} | {best.reason}")
        return best

    def determine_state(
        self, indicators: IndicatorResult, context: MarketContext
    ) -> MarketState:
        """지표 기반으로 현재 시장 상태 결정"""
        rsi = indicators.rsi
        bb_pct = indicators.bb_pct
        volume_ratio = indicators.volume_ratio
        macd_hist = indicators.macd_histogram

        # 트럼프 이벤트 (외부에서 설정)
        if context.trump_sentiment is not None and abs(context.trump_sentiment) > 0.7:
            new_state = MarketState.TRUMP_EVENT
            if is_valid_transition(context.current_state, new_state):
                return new_state

        # 거래량 급증
        if volume_ratio > 2.0:
            new_state = MarketState.VOLUME_SPIKE
            if is_valid_transition(context.current_state, new_state):
                return new_state

        # 과매도/과매수 (완화된 기준)
        if rsi < 30:
            new_state = MarketState.OVERSOLD
            if is_valid_transition(context.current_state, new_state):
                return new_state

        if rsi > 70:
            new_state = MarketState.OVERBOUGHT
            if is_valid_transition(context.current_state, new_state):
                return new_state

        # 볼린저 밴드 돌파
        if bb_pct > 1.0:
            new_state = MarketState.BREAKOUT_UP
            if is_valid_transition(context.current_state, new_state):
                return new_state

        if bb_pct < 0.0:
            new_state = MarketState.BREAKOUT_DOWN
            if is_valid_transition(context.current_state, new_state):
                return new_state

        # EMA 기반 추세
        if indicators.ema_9 > indicators.ema_21 and macd_hist > 0:
            new_state = MarketState.UPTREND
            if is_valid_transition(context.current_state, new_state):
                return new_state

        if indicators.ema_9 < indicators.ema_21 and macd_hist < 0:
            new_state = MarketState.DOWNTREND
            if is_valid_transition(context.current_state, new_state):
                return new_state

        # 횡보
        if 0.3 < bb_pct < 0.7 and abs(macd_hist) < indicators.price * 0.0005:
            new_state = MarketState.CONSOLIDATION
            if is_valid_transition(context.current_state, new_state):
                return new_state

        return context.current_state

    # === 개별 룰 (단타 최적화) ===

    def _rule_rsi_oversold(self, ind: IndicatorResult) -> Optional[RuleSignal]:
        """RSI 과매도 → 롱"""
        if ind.rsi < 25 and ind.volume_ratio > 1.5:
            conf = 0.80 if ind.rsi < 20 else 0.70
            return RuleSignal(
                action="long",
                confidence=conf,
                reason=f"RSI 과매도 (RSI:{ind.rsi:.1f}, Vol:{ind.volume_ratio:.1f}x)",
                suggested_state=MarketState.LONG_ENTRY,
            )
        return None

    def _rule_rsi_overbought(self, ind: IndicatorResult) -> Optional[RuleSignal]:
        """RSI 과매수 → 숏"""
        if ind.rsi > 75 and ind.volume_ratio > 1.5:
            conf = 0.80 if ind.rsi > 80 else 0.70
            return RuleSignal(
                action="short",
                confidence=conf,
                reason=f"RSI 과매수 (RSI:{ind.rsi:.1f}, Vol:{ind.volume_ratio:.1f}x)",
                suggested_state=MarketState.SHORT_ENTRY,
            )
        return None

    def _rule_rsi_bounce(self, ind: IndicatorResult) -> Optional[RuleSignal]:
        """RSI 반등/하락 시그널 (30~35 상향, 65~70 하향)"""
        if 30 < ind.rsi < 38 and ind.macd_histogram > 0:
            return RuleSignal(
                action="long",
                confidence=0.65,
                reason=f"RSI 과매도 반등 (RSI:{ind.rsi:.1f}, MACD+)",
            )
        if 62 < ind.rsi < 70 and ind.macd_histogram < 0:
            return RuleSignal(
                action="short",
                confidence=0.65,
                reason=f"RSI 과매수 하락 (RSI:{ind.rsi:.1f}, MACD-)",
            )
        return None

    def _rule_volume_spike_breakout(self, ind: IndicatorResult) -> Optional[RuleSignal]:
        """거래량 급증 + 볼린저 돌파"""
        if ind.volume_ratio > 2.0:
            if ind.bb_pct > 1.0 and ind.macd_histogram > 0:
                return RuleSignal(
                    action="long",
                    confidence=0.82,
                    reason=f"상방 돌파 + 거래량 {ind.volume_ratio:.1f}x",
                    suggested_state=MarketState.BREAKOUT_UP,
                )
            elif ind.bb_pct < 0.0 and ind.macd_histogram < 0:
                return RuleSignal(
                    action="short",
                    confidence=0.82,
                    reason=f"하방 돌파 + 거래량 {ind.volume_ratio:.1f}x",
                    suggested_state=MarketState.BREAKOUT_DOWN,
                )
        return None

    def _rule_volume_spike_momentum(self, ind: IndicatorResult) -> Optional[RuleSignal]:
        """거래량 급증 + 모멘텀 방향"""
        if ind.volume_ratio > 2.5:
            if ind.rsi > 55 and ind.macd_histogram > 0 and ind.ema_9 > ind.ema_21:
                return RuleSignal(
                    action="long",
                    confidence=0.75,
                    reason=f"거래량 급증 + 상승 모멘텀 (Vol:{ind.volume_ratio:.1f}x)",
                )
            elif ind.rsi < 45 and ind.macd_histogram < 0 and ind.ema_9 < ind.ema_21:
                return RuleSignal(
                    action="short",
                    confidence=0.75,
                    reason=f"거래량 급증 + 하락 모멘텀 (Vol:{ind.volume_ratio:.1f}x)",
                )
        return None

    def _rule_ema_cross(self, ind: IndicatorResult) -> Optional[RuleSignal]:
        """EMA 9/21 크로스 (조건 완화: EMA50 필수 아님)"""
        if ind.ema_9 > ind.ema_21 and ind.macd_histogram > 0 and ind.rsi < 65:
            return RuleSignal(
                action="long",
                confidence=0.68,
                reason=f"EMA 골든크로스 (RSI:{ind.rsi:.1f})",
                suggested_state=MarketState.UPTREND,
            )
        if ind.ema_9 < ind.ema_21 and ind.macd_histogram < 0 and ind.rsi > 35:
            return RuleSignal(
                action="short",
                confidence=0.68,
                reason=f"EMA 데드크로스 (RSI:{ind.rsi:.1f})",
                suggested_state=MarketState.DOWNTREND,
            )
        return None

    def _rule_ema_pullback(self, ind: IndicatorResult) -> Optional[RuleSignal]:
        """추세 중 EMA21 되돌림 매수/매도"""
        # 상승 추세에서 EMA21 근처까지 눌렸을 때
        if (
            ind.ema_9 > ind.ema_21
            and ind.ema_21 > ind.ema_50
            and abs(ind.price - ind.ema_21) / ind.ema_21 < 0.003  # 가격이 EMA21의 0.3% 이내
            and ind.rsi > 40
            and ind.rsi < 55
        ):
            return RuleSignal(
                action="long",
                confidence=0.72,
                reason=f"상승추세 EMA21 되돌림 (RSI:{ind.rsi:.1f})",
            )
        # 하락 추세에서 EMA21 근처까지 반등했을 때
        if (
            ind.ema_9 < ind.ema_21
            and ind.ema_21 < ind.ema_50
            and abs(ind.price - ind.ema_21) / ind.ema_21 < 0.003
            and ind.rsi < 60
            and ind.rsi > 45
        ):
            return RuleSignal(
                action="short",
                confidence=0.72,
                reason=f"하락추세 EMA21 되돌림 (RSI:{ind.rsi:.1f})",
            )
        return None

    def _rule_bollinger_squeeze(self, ind: IndicatorResult) -> Optional[RuleSignal]:
        """볼린저 스퀴즈 돌파"""
        band_width = (ind.bb_upper - ind.bb_lower) / ind.bb_middle
        if band_width < 0.03:  # 0.02 → 0.03 완화
            if ind.price > ind.bb_upper:
                return RuleSignal(
                    action="long",
                    confidence=0.78,
                    reason=f"BB 스퀴즈 상방돌파 (폭:{band_width:.4f})",
                    suggested_state=MarketState.BREAKOUT_UP,
                )
            elif ind.price < ind.bb_lower:
                return RuleSignal(
                    action="short",
                    confidence=0.78,
                    reason=f"BB 스퀴즈 하방돌파 (폭:{band_width:.4f})",
                    suggested_state=MarketState.BREAKOUT_DOWN,
                )
        return None

    def _rule_bollinger_bounce(self, ind: IndicatorResult) -> Optional[RuleSignal]:
        """볼린저 밴드 바운스 (밴드 터치 후 반전)"""
        if ind.bb_pct < 0.05 and ind.rsi < 35 and ind.macd_histogram > 0:
            return RuleSignal(
                action="long",
                confidence=0.73,
                reason=f"BB 하단 바운스 (BB%:{ind.bb_pct:.2f}, RSI:{ind.rsi:.1f})",
            )
        if ind.bb_pct > 0.95 and ind.rsi > 65 and ind.macd_histogram < 0:
            return RuleSignal(
                action="short",
                confidence=0.73,
                reason=f"BB 상단 바운스 (BB%:{ind.bb_pct:.2f}, RSI:{ind.rsi:.1f})",
            )
        return None

    def _rule_macd_cross(self, ind: IndicatorResult) -> Optional[RuleSignal]:
        """MACD 크로스"""
        if ind.macd > ind.macd_signal and ind.macd_histogram > 0 and ind.rsi < 55:
            return RuleSignal(
                action="long",
                confidence=0.67,
                reason=f"MACD 골든크로스 (RSI:{ind.rsi:.1f})",
            )
        elif ind.macd < ind.macd_signal and ind.macd_histogram < 0 and ind.rsi > 45:
            return RuleSignal(
                action="short",
                confidence=0.67,
                reason=f"MACD 데드크로스 (RSI:{ind.rsi:.1f})",
            )
        return None

    def _rule_macd_momentum(self, ind: IndicatorResult) -> Optional[RuleSignal]:
        """MACD 히스토그램 강한 모멘텀"""
        # 히스토그램이 가격 대비 강한 비율인 경우
        hist_ratio = abs(ind.macd_histogram) / ind.price if ind.price > 0 else 0
        if hist_ratio > 0.001:  # 강한 모멘텀
            if ind.macd_histogram > 0 and ind.volume_ratio > 1.3:
                return RuleSignal(
                    action="long",
                    confidence=0.70,
                    reason=f"MACD 강한 상승 모멘텀 (hist_ratio:{hist_ratio:.4f})",
                )
            elif ind.macd_histogram < 0 and ind.volume_ratio > 1.3:
                return RuleSignal(
                    action="short",
                    confidence=0.70,
                    reason=f"MACD 강한 하락 모멘텀 (hist_ratio:{hist_ratio:.4f})",
                )
        return None

    def _rule_multi_confluence(self, ind: IndicatorResult) -> Optional[RuleSignal]:
        """다중 지표 합류 (3개 이상 동의 시 고확신)"""
        long_score = 0
        short_score = 0

        # RSI
        if ind.rsi < 40:
            long_score += 1
        elif ind.rsi > 60:
            short_score += 1

        # MACD
        if ind.macd_histogram > 0:
            long_score += 1
        elif ind.macd_histogram < 0:
            short_score += 1

        # EMA
        if ind.ema_9 > ind.ema_21:
            long_score += 1
        elif ind.ema_9 < ind.ema_21:
            short_score += 1

        # 볼린저
        if ind.bb_pct < 0.2:
            long_score += 1
        elif ind.bb_pct > 0.8:
            short_score += 1

        # 거래량
        if ind.volume_ratio > 1.5:
            long_score += 1 if ind.macd_histogram > 0 else 0
            short_score += 1 if ind.macd_histogram < 0 else 0

        if long_score >= 3:
            conf = 0.70 + (long_score - 3) * 0.08  # 3개=0.70, 4개=0.78, 5개=0.86
            return RuleSignal(
                action="long",
                confidence=min(conf, 0.90),
                reason=f"다중 합류 롱 ({long_score}/5 지표 동의)",
            )
        if short_score >= 3:
            conf = 0.70 + (short_score - 3) * 0.08
            return RuleSignal(
                action="short",
                confidence=min(conf, 0.90),
                reason=f"다중 합류 숏 ({short_score}/5 지표 동의)",
            )
        return None

    def _rule_funding_rate_extreme(
        self, ind: IndicatorResult, ctx: MarketContext
    ) -> Optional[RuleSignal]:
        """펀딩비 극단값 → 반대 포지션"""
        if ctx.funding_rate > 0.03:  # 0.05 → 0.03 완화
            return RuleSignal(
                action="short",
                confidence=0.72,
                reason=f"펀딩비 과열 (롱 쏠림: {ctx.funding_rate:.4f})",
            )
        elif ctx.funding_rate < -0.03:
            return RuleSignal(
                action="long",
                confidence=0.72,
                reason=f"펀딩비 과열 (숏 쏠림: {ctx.funding_rate:.4f})",
            )
        return None
