"""Limits on the demo's chat, because every message is paid for by the owner of the API key."""

import threading
from datetime import UTC, datetime

MAX_PER_VISIT = 10
MAX_PER_DAY = 100  # all visitors together
MAX_CHARS = 300


class DailyCount:
    """Messages from all visitors since midnight UTC.

    It is only in memory, so it starts over when the app restarts or wakes up. The limit that
    always holds is the monthly spend limit on the API key's workspace.
    """

    def __init__(self, limit=MAX_PER_DAY, today=lambda: datetime.now(UTC).date()):
        self.limit, self.today = limit, today
        self.day, self.used = None, 0
        self.lock = threading.Lock()  # each visitor runs in a thread of their own

    def take(self):
        """Count one message. Return False, without counting it, if the day's limit is reached."""
        with self.lock:
            if self.day != self.today():
                self.day, self.used = self.today(), 0
            if self.used >= self.limit:
                return False
            self.used += 1
            return True


# Streamlit runs the page's script again on every click, but an imported module only once.
EVERYONE = DailyCount()
