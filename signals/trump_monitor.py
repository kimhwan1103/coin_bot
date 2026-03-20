import asyncio
import aiohttp
from datetime import datetime, timedelta
from langchain_groq import ChatGroq
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import JsonOutputParser
from pydantic import BaseModel, Field
from config import Config
from utils.logger import logger


class SentimentResult(BaseModel):
    """감성 분석 결과"""
    sentiment: float = Field(description="-1.0(매우 부정) ~ 1.0(매우 긍정)")
    crypto_relevant: bool = Field(description="크립토 시장과 관련 있는 내용인지")
    impact_level: str = Field(description="'high', 'medium', 'low', 'none'")
    summary: str = Field(description="핵심 내용 요약 (한국어)")


SENTIMENT_PROMPT = ChatPromptTemplate.from_messages([
    ("system", """너는 암호화폐 시장에 영향을 미치는 뉴스/소셜 감성 분석 전문가다.

주어진 텍스트가 크립토 시장에 미치는 영향을 분석하라.

## 분석 기준
- Bitcoin, crypto, blockchain, DeFi, tariff, Fed, rate, regulation 등 키워드 감지
- 트럼프 관련: 규제 완화=긍정, 규제 강화=부정, 관세=부정 (달러 약세 기대 시 긍정)
- 매크로: 금리 인하=긍정, 금리 인상=부정, 양적완화=긍정

반드시 JSON 형식으로 응답하라.
{format_instructions}"""),
    ("human", "분석할 텍스트:\n{text}"),
])


class TrumpMonitor:
    """트럼프/소셜 미디어 모니터링"""

    def __init__(self):
        self.llm = ChatGroq(
            api_key=Config.GROQ_API_KEY,
            model_name=Config.GROQ_MODEL_LIGHT,
            temperature=0.0,
            max_tokens=300,
        )
        self.parser = JsonOutputParser(pydantic_object=SentimentResult)
        self.last_check = datetime.now()
        self.cached_sentiment: float | None = None

    async def fetch_trump_posts(self) -> list[str]:
        """Truth Social 포스트 수집 (RSS/미러 봇 기반)

        실제 운영 시에는 아래 소스 중 택일:
        1. Truth Social RSS 미러
        2. @TruthSocialBot 류의 X/Twitter 미러 봇 API
        3. 직접 크롤링 (rate limit 주의)
        """
        posts = []

        # X/Twitter에서 트럼프 관련 최신 포스트 수집
        # 실제 구현 시 Twitter API v2 또는 Nitter 등 사용
        mirror_sources = [
            "https://truthsocial.com/api/v1/accounts/107780257626128497/statuses",
        ]

        async with aiohttp.ClientSession() as session:
            for url in mirror_sources:
                try:
                    async with session.get(url, timeout=aiohttp.ClientTimeout(total=10)) as resp:
                        if resp.status == 200:
                            data = await resp.json()
                            for post in data[:5]:  # 최근 5개
                                content = post.get("content", "")
                                if content:
                                    posts.append(content)
                except Exception as e:
                    logger.debug(f"Truth Social 수집 실패: {e}")

        return posts

    async def fetch_crypto_news(self) -> list[str]:
        """크립토 관련 뉴스 헤드라인 수집"""
        headlines = []

        news_urls = [
            "https://min-api.cryptocompare.com/data/v2/news/?lang=EN&categories=BTC,ETH",
        ]

        async with aiohttp.ClientSession() as session:
            for url in news_urls:
                try:
                    async with session.get(url, timeout=aiohttp.ClientTimeout(total=10)) as resp:
                        if resp.status == 200:
                            data = await resp.json()
                            for article in data.get("Data", [])[:10]:
                                headlines.append(article.get("title", ""))
                except Exception as e:
                    logger.debug(f"뉴스 수집 실패: {e}")

        return headlines

    async def analyze_sentiment(self, text: str) -> SentimentResult:
        """텍스트 감성 분석"""
        chain = SENTIMENT_PROMPT | self.llm | self.parser

        try:
            result = await chain.ainvoke({
                "text": text,
                "format_instructions": self.parser.get_format_instructions(),
            })
            return SentimentResult(**result)
        except Exception as e:
            logger.error(f"감성 분석 실패: {e}")
            return SentimentResult(
                sentiment=0.0,
                crypto_relevant=False,
                impact_level="none",
                summary="분석 실패",
            )

    async def get_market_sentiment(self) -> tuple[float | None, str]:
        """종합 시장 감성 점수 반환

        Returns:
            (sentiment_score, summary)
            sentiment_score: -1.0 ~ 1.0 또는 None (데이터 없음)
        """
        # 5분마다만 갱신
        if (
            self.cached_sentiment is not None
            and datetime.now() - self.last_check < timedelta(minutes=5)
        ):
            return self.cached_sentiment, "캐시된 감성 데이터 사용"

        all_texts = []

        # 데이터 수집 (병렬)
        trump_posts, news = await asyncio.gather(
            self.fetch_trump_posts(),
            self.fetch_crypto_news(),
        )
        all_texts.extend(trump_posts)
        all_texts.extend(news)

        if not all_texts:
            return None, "소셜/뉴스 데이터 없음"

        # 상위 5개만 분석 (Groq 비용 절약)
        texts_to_analyze = all_texts[:5]
        sentiments = []
        summaries = []

        for text in texts_to_analyze:
            result = await self.analyze_sentiment(text)
            if result.crypto_relevant:
                # impact에 따른 가중치
                weight = {"high": 3.0, "medium": 2.0, "low": 1.0, "none": 0.0}
                w = weight.get(result.impact_level, 0.0)
                if w > 0:
                    sentiments.append(result.sentiment * w)
                    summaries.append(result.summary)

        if not sentiments:
            self.cached_sentiment = None
            self.last_check = datetime.now()
            return None, "크립토 관련 소셜 데이터 없음"

        avg_sentiment = sum(sentiments) / sum(abs(s) for s in sentiments) if sentiments else 0
        avg_sentiment = max(-1.0, min(1.0, avg_sentiment))

        self.cached_sentiment = avg_sentiment
        self.last_check = datetime.now()

        summary = " | ".join(summaries[:3])
        logger.info(f"[SOCIAL] 감성: {avg_sentiment:+.2f} | {summary}")

        return avg_sentiment, summary
