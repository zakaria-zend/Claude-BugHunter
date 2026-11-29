"""
Tracks daily/per-minute request usage per provider, persisted to disk so
quota state survives across process restarts (critical for multi-day CTF
runs on free-tier limits). Not yet wired into ProviderClient — see the
call() path in providers.py for where this would plug in next.
"""

import json
import time
from pathlib import Path
from dataclasses import dataclass, asdict

STATE_FILE = Path(".budget_state.json")


@dataclass
class ProviderUsage:
    requests_today: int = 0
    day_started_at: float = 0.0
    requests_this_minute: int = 0
    minute_started_at: float = 0.0


class BudgetTracker:
    def __init__(self, state_file: Path = STATE_FILE):
        self.state_file = state_file
        self.usage: dict[str, ProviderUsage] = {}
        self._load()

    def _load(self):
        if self.state_file.exists():
            raw = json.loads(self.state_file.read_text())
            for name, data in raw.items():
                self.usage[name] = ProviderUsage(**data)

    def _save(self):
        raw = {name: asdict(u) for name, u in self.usage.items()}
        self.state_file.write_text(json.dumps(raw, indent=2))

    def _get(self, provider_name: str) -> ProviderUsage:
        if provider_name not in self.usage:
            now = time.time()
            self.usage[provider_name] = ProviderUsage(day_started_at=now, minute_started_at=now)
        return self.usage[provider_name]

    def _roll_windows(self, u: ProviderUsage):
        now = time.time()
        if now - u.day_started_at > 86400:
            u.requests_today = 0
            u.day_started_at = now
        if now - u.minute_started_at > 60:
            u.requests_this_minute = 0
            u.minute_started_at = now

    def can_call(self, provider_name: str, rpd_limit: int, rpm_limit: int) -> bool:
        u = self._get(provider_name)
        self._roll_windows(u)
        return u.requests_today < rpd_limit and u.requests_this_minute < rpm_limit

    def record(self, provider_name: str):
        u = self._get(provider_name)
        self._roll_windows(u)
        u.requests_today += 1
        u.requests_this_minute += 1
        self._save()

    def status(self) -> dict:
        out = {}
        for name, u in self.usage.items():
            self._roll_windows(u)
            out[name] = {"requests_today": u.requests_today, "requests_this_minute": u.requests_this_minute}
        return out


if __name__ == "__main__":
    tracker = BudgetTracker(state_file=Path("/tmp/test_budget.json"))
    print("Can call groq (limit 5/day, 2/min)?", tracker.can_call("groq", rpd_limit=5, rpm_limit=2))
    tracker.record("groq")
    tracker.record("groq")
    print("After 2 calls, can call again (rpm_limit=2)?", tracker.can_call("groq", rpd_limit=5, rpm_limit=2))
    print("Status:", tracker.status())
