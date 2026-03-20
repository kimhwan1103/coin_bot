from langchain_groq import ChatGroq
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import JsonOutputParser
from pydantic import BaseModel, Field
from config import Config
from state_graph.states import MarketContext, MarketState, get_possible_transitions
from indicators.technical import IndicatorResult
from utils.logger import logger


class LLMAnalysis(BaseModel):
    """LLM 분석 결과 구조화"""
    action: str = Field(description="'long', 'short', 'hold' 중 하나")
    confidence: float = Field(description="0.0 ~ 1.0 사이의 확신도")
    target_state: str = Field(description="전이할 시장 상태")
    reason: str = Field(description="판단 근거 (한국어, 1~2문장)")
    risk_note: str = Field(description="주요 리스크 요인")


ANALYSIS_PROMPT = ChatPromptTemplate.from_messages([
    ("system", """너는 암호화폐 단타 트레이딩 전문가 AI다.
주어진 기술적 지표와 시장 상태를 분석하여 매매 판단을 내려라.

## 규칙
1. 반드시 JSON 형식으로만 응답하라.
2. action은 'long', 'short', 'hold' 중 하나만 가능.
3. confidence는 0.0 ~ 1.0 사이. 0.85 이상일 때만 매매 권장.
4. target_state는 반드시 아래 허용된 상태 중 하나여야 한다:
   {possible_states}
5. $10 소액 계좌이므로 확실한 기회에만 진입하라.
6. 손익비(R:R) 2.5:1 이상인 자리만 추천하라.

## 응답 형식
{format_instructions}"""),
    ("human", """## 현재 시장 데이터 ({symbol})

### 기술적 지표
- 가격: {price:.4f}
- RSI(14): {rsi:.2f}
- MACD: {macd:.4f} (시그널: {macd_signal:.4f}, 히스토그램: {macd_histogram:.4f})
- 볼린저밴드: 상단={bb_upper:.4f}, 중간={bb_middle:.4f}, 하단={bb_lower:.4f}, %B={bb_pct:.4f}
- EMA: 9={ema_9:.4f}, 21={ema_21:.4f}, 50={ema_50:.4f}
- ATR(14): {atr:.4f}
- 거래량 비율: {volume_ratio:.2f}x (평균 대비)
- OBV 변화: {obv_change:.2f}%

### 시장 상태
- 현재 상태: {current_state}
- 이전 상태: {previous_state}
- 펀딩비: {funding_rate:.6f}
- 트럼프 감성: {trump_sentiment}

### 룰 베이스 참고
- 룰 판단: {rule_action} (확신도: {rule_confidence:.2f})
- 룰 사유: {rule_reason}

위 데이터를 종합 분석하여 JSON으로 응답하라."""),
])


class LLMAnalyst:
    """Groq LLM 기반 시장 분석가"""

    def __init__(self):
        self.llm = ChatGroq(
            api_key=Config.GROQ_API_KEY,
            model_name=Config.GROQ_MODEL_MAIN,
            temperature=0.1,
            max_tokens=500,
        )
        self.parser = JsonOutputParser(pydantic_object=LLMAnalysis)

    async def analyze(
        self,
        indicators: IndicatorResult,
        context: MarketContext,
        rule_action: str,
        rule_confidence: float,
        rule_reason: str,
    ) -> LLMAnalysis:
        """시장 데이터를 LLM으로 종합 분석"""

        possible = get_possible_transitions(context.current_state)
        possible_names = [s.value for s in possible]

        chain = ANALYSIS_PROMPT | self.llm | self.parser

        try:
            result = await chain.ainvoke({
                "symbol": context.symbol,
                "price": indicators.price,
                "rsi": indicators.rsi,
                "macd": indicators.macd,
                "macd_signal": indicators.macd_signal,
                "macd_histogram": indicators.macd_histogram,
                "bb_upper": indicators.bb_upper,
                "bb_middle": indicators.bb_middle,
                "bb_lower": indicators.bb_lower,
                "bb_pct": indicators.bb_pct,
                "ema_9": indicators.ema_9,
                "ema_21": indicators.ema_21,
                "ema_50": indicators.ema_50,
                "atr": indicators.atr,
                "volume_ratio": indicators.volume_ratio,
                "obv_change": indicators.obv_change,
                "current_state": context.current_state.value,
                "previous_state": context.previous_state.value if context.previous_state else "none",
                "funding_rate": context.funding_rate,
                "trump_sentiment": context.trump_sentiment or "N/A",
                "rule_action": rule_action,
                "rule_confidence": rule_confidence,
                "rule_reason": rule_reason,
                "possible_states": possible_names,
                "format_instructions": self.parser.get_format_instructions(),
            })

            analysis = LLMAnalysis(**result)

            # 환각 방지: target_state가 유효한 전이인지 검증
            if analysis.target_state not in possible_names:
                logger.warning(
                    f"[LLM] 무효한 상태 전이 시도: {analysis.target_state} "
                    f"(허용: {possible_names}) → hold로 강제 변환"
                )
                analysis.action = "hold"
                analysis.confidence = 0.0
                analysis.target_state = context.current_state.value

            logger.info(
                f"[LLM] {analysis.action} | conf: {analysis.confidence:.2f} | "
                f"state: {analysis.target_state} | {analysis.reason}"
            )
            return analysis

        except Exception as e:
            logger.error(f"[LLM] 분석 실패: {e}")
            return LLMAnalysis(
                action="hold",
                confidence=0.0,
                target_state=context.current_state.value,
                reason=f"LLM 분석 실패: {str(e)}",
                risk_note="LLM 오류로 매매 보류",
            )
