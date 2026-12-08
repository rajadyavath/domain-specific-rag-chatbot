"""Explicitly injected inference provider; no external network by default."""
from concurrent.futures import ThreadPoolExecutor, TimeoutError
from dataclasses import dataclass
from threading import BoundedSemaphore
from typing import Protocol


@dataclass(frozen=True)
class Generation:
    answer: str
    used_indices: tuple[int, ...]
    verification_status: str = 'unverified'


class Provider(Protocol):
    name: str
    modes: tuple[str, ...]

    def generate(self, question: str, evidence: list[dict], mode: str) -> Generation: ...


class InferenceUnavailable(Exception):
    pass


class InferenceTimeout(Exception):
    pass


class InferenceService:
    def __init__(self, provider=None, timeout=60):
        self.provider = provider
        self.timeout = timeout
        self.slot = BoundedSemaphore(1)
        self.pool = ThreadPoolExecutor(max_workers=1) if provider else None

    def health(self):
        return {'status': 'configured' if self.provider else 'unavailable',
                'provider': self.provider.name if self.provider else 'not_configured'}

    def modes(self):
        return list(self.provider.modes) if self.provider else []

    def generate(self, question, evidence, mode):
        if mode not in self.modes() or not self.slot.acquire(blocking=False):
            raise InferenceUnavailable()
        try:
            future = self.pool.submit(self.provider.generate, question, evidence, mode)
        except Exception:
            self.slot.release()
            raise InferenceUnavailable() from None
        future.add_done_callback(lambda _: self.slot.release())
        try:
            result = future.result(timeout=self.timeout)
        except TimeoutError:
            raise InferenceTimeout() from None
        except Exception:
            raise InferenceUnavailable() from None
        if (not isinstance(result, Generation) or not isinstance(result.answer, str)
                or not result.answer.strip() or len(result.answer) > 16000
                or not isinstance(result.used_indices, tuple)
                or any(type(i) is not int or not 0 <= i < len(evidence) for i in result.used_indices)
                or result.verification_status not in ('unverified', 'supported', 'uncertain', 'potential_contradiction', 'abstained')):
            raise InferenceUnavailable()
        return result

    def close(self):
        if self.pool:
            self.pool.shutdown(wait=False, cancel_futures=True)
