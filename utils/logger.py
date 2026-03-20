import sys
from loguru import logger

# 기본 로거 제거 후 재설정
logger.remove()

# 콘솔 출력
logger.add(
    sys.stdout,
    format="<green>{time:HH:mm:ss}</green> | <level>{level:<7}</level> | <cyan>{name}</cyan> - {message}",
    level="INFO",
)

# 파일 로깅 (거래 기록)
logger.add(
    "logs/trades_{time:YYYY-MM-DD}.log",
    format="{time:YYYY-MM-DD HH:mm:ss} | {level:<7} | {name} - {message}",
    level="DEBUG",
    rotation="1 day",
    retention="30 days",
)

# 상태 전이 로깅
logger.add(
    "logs/state_transitions_{time:YYYY-MM-DD}.log",
    format="{time:YYYY-MM-DD HH:mm:ss} | {message}",
    level="INFO",
    filter=lambda record: "state_transition" in record["extra"],
    rotation="1 day",
)


def log_trade(action: str, symbol: str, price: float, amount: float, reason: str):
    logger.info(f"[TRADE] {action} {symbol} @ {price:.4f} | amt: {amount:.4f} | reason: {reason}")


def log_state_transition(from_state: str, to_state: str, trigger: str):
    logger.bind(state_transition=True).info(
        f"{from_state} -> {to_state} | trigger: {trigger}"
    )
