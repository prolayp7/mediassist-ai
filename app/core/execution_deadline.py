from __future__ import annotations

import math
import time
from collections.abc import Callable


class ExecutionDeadlineExceeded(TimeoutError):
    code = "INDEXING_EXECUTION_DEADLINE_EXCEEDED"

    def __init__(self) -> None:
        super().__init__("The indexing execution deadline was exceeded.")


class ExecutionDeadline:
    def __init__(
        self,
        execution_timeout_seconds: float,
        result_timeout_seconds: float,
        safety_margin_seconds: float,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        values = (
            execution_timeout_seconds,
            result_timeout_seconds,
            safety_margin_seconds,
        )
        if any(not math.isfinite(value) or value <= 0 for value in values):
            raise ValueError("Execution deadline settings must be positive.")

        self._clock = clock
        self._deadline = clock() + execution_timeout_seconds
        self._result_timeout_seconds = result_timeout_seconds
        self._safety_margin_seconds = safety_margin_seconds

    @property
    def remaining_seconds(self) -> float:
        return max(0.0, self._deadline - self._clock())

    def check_work_budget(self) -> None:
        if self._work_budget_seconds() < 0.001:
            raise ExecutionDeadlineExceeded()

    def timeout_for_operation(
        self,
        maximum_timeout_seconds: float,
        *,
        minimum_timeout_seconds: float = 0.001,
    ) -> float:
        if (
            not math.isfinite(maximum_timeout_seconds)
            or maximum_timeout_seconds <= 0
            or not math.isfinite(minimum_timeout_seconds)
            or minimum_timeout_seconds <= 0
        ):
            raise ValueError("Operation timeout settings must be positive.")

        work_budget = self._work_budget_seconds()
        if work_budget < minimum_timeout_seconds:
            raise ExecutionDeadlineExceeded()
        return min(maximum_timeout_seconds, work_budget)

    def timeout_for_result_submission(
        self,
        maximum_timeout_seconds: float,
    ) -> float:
        if not math.isfinite(maximum_timeout_seconds) or maximum_timeout_seconds <= 0:
            raise ValueError("Result timeout must be positive.")

        callback_budget = (
            self.remaining_seconds - self._safety_margin_seconds
        )
        if callback_budget < 0.001:
            raise ExecutionDeadlineExceeded()
        return min(maximum_timeout_seconds, callback_budget)

    def sleep_before_retry(self, delay_seconds: float) -> None:
        if not math.isfinite(delay_seconds) or delay_seconds < 0:
            raise ValueError("Retry delay must be non-negative.")
        if self._work_budget_seconds() <= delay_seconds:
            raise ExecutionDeadlineExceeded()

        time.sleep(delay_seconds)
        self.check_work_budget()

    def _work_budget_seconds(self) -> float:
        return (
            self.remaining_seconds
            - self._result_timeout_seconds
            - self._safety_margin_seconds
        )
