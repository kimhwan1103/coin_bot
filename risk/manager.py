from datetime import datetime, date
from config import Config
from utils.logger import logger


class RiskManager:
    """리스크 관리 - Phase별 적응형 포지션 관리"""

    def __init__(self):
        self.balance = Config.INITIAL_BALANCE
        self.daily_trades = 0
        self.consecutive_losses = 0
        self.today = date.today()
        self.trade_log: list[dict] = []

    def _reset_daily(self):
        """일일 카운터 리셋"""
        if date.today() != self.today:
            self.today = date.today()
            self.daily_trades = 0
            logger.info("일일 거래 카운터 리셋")

    def get_phase(self) -> int:
        """현재 자금 기반 Phase 결정"""
        if self.balance < 30:
            return 1
        elif self.balance < 100:
            return 2
        return 3

    def get_phase_config(self) -> dict:
        return Config.PHASE_CONFIG[self.get_phase()]

    def can_trade(self) -> tuple[bool, str]:
        """거래 가능 여부 판단"""
        self._reset_daily()
        cfg = self.get_phase_config()

        if self.balance < Config.MIN_BALANCE:
            return False, f"최소 잔고 미달 (${self.balance:.2f} < ${Config.MIN_BALANCE})"

        if self.consecutive_losses >= cfg["max_consecutive_losses"]:
            return False, f"연속 손절 {self.consecutive_losses}회 → 쿨다운"

        if self.daily_trades >= cfg["max_daily_trades"]:
            return False, f"일일 거래 한도 초과 ({self.daily_trades}/{cfg['max_daily_trades']})"

        return True, "거래 가능"

    def calculate_position_size(self, confidence: float) -> float:
        """포지션 크기 계산 (USDT 기준, $10 고배율 최적화)"""
        cfg = self.get_phase_config()

        if confidence < cfg["min_confidence"]:
            return 0.0

        # 확신도 비례 포지션
        base = self.balance * cfg["max_position_ratio"]
        size = base * confidence

        # 잔고의 60% 초과 금지 (고배율이므로 마진 자체는 작아도 됨)
        max_size = self.balance * 0.6
        size = min(size, max_size)

        # 최소 주문 금액 ($2 이상이면 거래)
        if size < 2.0:
            if self.balance >= 4.0:
                size = 2.0
            else:
                return 0.0

        return round(size, 2)

    def get_leverage(self, confidence: float) -> int:
        """확신도 기반 레버리지 결정 ($10 고배율 전략)"""
        cfg = self.get_phase_config()
        max_lev = cfg["max_leverage"]

        # $10 시드에서는 레버리지를 적극 활용
        # SL이 타이트하므로 실질 리스크는 제한됨
        if confidence >= 0.85:
            return max_lev
        elif confidence >= 0.75:
            return max(1, int(max_lev * 0.85))
        elif confidence >= 0.65:
            return max(1, int(max_lev * 0.7))
        else:
            return max(1, int(max_lev * 0.6))

    def calculate_stop_loss(self, entry_price: float, side: str) -> float:
        """손절가 계산"""
        cfg = self.get_phase_config()
        sl_pct = cfg["stop_loss_pct"]

        if side == "long":
            return entry_price * (1 - sl_pct)
        else:
            return entry_price * (1 + sl_pct)

    def calculate_take_profit(self, entry_price: float, side: str) -> float:
        """익절가 계산 (손익비 최소 2.5:1 보장)"""
        cfg = self.get_phase_config()
        tp_pct = cfg["take_profit_pct"]

        # 손익비 체크
        sl_pct = cfg["stop_loss_pct"]
        if tp_pct / sl_pct < Config.MIN_RISK_REWARD_RATIO:
            tp_pct = sl_pct * Config.MIN_RISK_REWARD_RATIO

        if side == "long":
            return entry_price * (1 + tp_pct)
        else:
            return entry_price * (1 - tp_pct)

    def validate_risk_reward(self, entry: float, sl: float, tp: float) -> bool:
        """손익비 검증"""
        risk = abs(entry - sl)
        reward = abs(tp - entry)
        if risk == 0:
            return False
        rr = reward / risk
        return rr >= Config.MIN_RISK_REWARD_RATIO

    def record_trade(self, result: str, pnl: float):
        """거래 결과 기록"""
        self.daily_trades += 1
        self.balance += pnl

        if result == "win":
            self.consecutive_losses = 0
        elif result == "loss":
            self.consecutive_losses += 1

        self.trade_log.append({
            "time": datetime.now().isoformat(),
            "result": result,
            "pnl": pnl,
            "balance": self.balance,
            "phase": self.get_phase(),
        })

        logger.info(
            f"[RISK] {result.upper()} | PnL: ${pnl:+.2f} | "
            f"Balance: ${self.balance:.2f} | Phase: {self.get_phase()} | "
            f"연속손실: {self.consecutive_losses}"
        )

    def get_status(self) -> dict:
        """현재 리스크 상태 요약"""
        cfg = self.get_phase_config()
        can, reason = self.can_trade()
        return {
            "balance": self.balance,
            "phase": self.get_phase(),
            "can_trade": can,
            "reason": reason,
            "daily_trades": f"{self.daily_trades}/{cfg['max_daily_trades']}",
            "consecutive_losses": self.consecutive_losses,
            "max_position": self.calculate_position_size(1.0),
        }
