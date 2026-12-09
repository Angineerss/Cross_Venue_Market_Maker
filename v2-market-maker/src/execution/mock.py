"""네트워크를 치지 않는 mock 어댑터.

실제 거래소 대신 Guard 결정을 받아 '제출했다'고만 기록한다.
APP_ENV=local 일 때 로더가 이 어댑터를 강제한다.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import List

from .guard import ExecutionGuard
from .types import OrderDecision, OrderIntent, Quote


@dataclass
class MockSubmission:
    decision: OrderDecision


@dataclass
class MockAdapter:
    guard: ExecutionGuard
    dry_run: bool = True
    history: List[MockSubmission] = field(default_factory=list)

    def submit(self, intent: OrderIntent, quote: Quote) -> OrderDecision:
        decision = self.guard.prepare(intent, quote)

        if not decision.accepted:
            self.history.append(MockSubmission(decision=decision))
            return decision

        if self.dry_run:
            # Guard 는 통과했다. 네트워크로만 보내지 않는다.
            # accepted=True 를 유지해야 슬리피지 캡 거절과 혼동되지 않는다.
            dry = OrderDecision(
                accepted=True,
                prepared=decision.prepared,
                reject_reason=None,
                detail="dry_run=True; prepared but not sent to network",
            )
            self.history.append(MockSubmission(decision=dry))
            return dry

        self.history.append(MockSubmission(decision=decision))
        return decision
