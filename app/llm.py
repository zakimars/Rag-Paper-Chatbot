"""Client LLM. Default Gemini (free tier di Google AI Studio). Mudah diganti provider lain
selama mengimplementasikan method `generate`."""
from __future__ import annotations

import logging
import re
import time
from typing import Protocol

log = logging.getLogger("rag-llm")

# 429 = kena rate limit, 500/503/504 = server Gemini sedang sibuk/gangguan sementara
RETRYABLE_CODES = {429, 500, 502, 503, 504}


class QuotaExhausted(RuntimeError):
    """Kuota harian API habis: mencoba ulang tidak ada gunanya sampai kuota di-reset."""


def quota_details(err: Exception) -> tuple[bool, float | None]:
    """Baca error 429 Gemini -> (apakah kuota HARIAN habis, saran jeda dalam detik jika ada)."""
    text = str(err)
    daily = bool(re.search(r"PerDay|per day", text, re.I))
    m = re.search(r"retryDelay['\"]?\s*:\s*['\"](\d+(?:\.\d+)?)s", text)
    return daily, (float(m.group(1)) if m else None)


class LLM(Protocol):
    def generate(self, system: str, prompt: str) -> str: ...


class GeminiLLM:
    def __init__(self, api_key: str, model: str, temperature: float = 0.2, max_retries: int = 4,
                 backoff_seconds: float = 10.0):
        if not api_key:
            raise RuntimeError("GEMINI_API_KEY belum di-set. Buat key gratis di https://aistudio.google.com/apikey")
        from google import genai
        from google.genai import types

        # timeout 120 detik agar request yang macet tidak menggantung selamanya
        self._client = genai.Client(api_key=api_key, http_options=types.HttpOptions(timeout=120_000))
        self._types = types
        self.model = model
        self.temperature = temperature
        self.max_retries = max_retries
        self.backoff_seconds = backoff_seconds

    def _call(self, system: str, prompt: str) -> str:
        resp = self._client.models.generate_content(
            model=self.model,
            contents=prompt,
            config=self._types.GenerateContentConfig(system_instruction=system, temperature=self.temperature),
        )
        return (resp.text or "").strip()

    def generate(self, system: str, prompt: str) -> str:
        return with_retry(lambda: self._call(system, prompt), self.max_retries, self.backoff_seconds)


def with_retry(fn, max_retries: int = 4, backoff_seconds: float = 10.0, sleep=time.sleep):
    """Ulangi panggilan saat server sibuk (503) atau kena limit per menit (429): tunggu 10s, 20s, 40s, ...
    Kalau kuota HARIAN yang habis, langsung berhenti (QuotaExhausted) karena menunggu tidak akan membantu."""
    for attempt in range(max_retries + 1):
        try:
            return fn()
        except Exception as e:  # noqa: BLE001
            code = getattr(e, "code", None)
            if code == 429:
                daily, suggested = quota_details(e)
                if daily:
                    raise QuotaExhausted(
                        "Kuota harian Gemini untuk model ini habis. Tunggu reset (tengah malam waktu Pasifik, "
                        "sekitar pukul 15.00 WIB) atau ganti LLM_MODEL/JUDGE_MODEL ke model lain."
                    ) from e
            if code not in RETRYABLE_CODES or attempt == max_retries:
                raise
            wait = backoff_seconds * (2**attempt)
            if code == 429:
                _, suggested = quota_details(e)
                if suggested:
                    wait = min(suggested + 1, 120)
            log.warning("Gemini error %s, coba lagi dalam %.0f detik (percobaan %d/%d)", code, wait,
                        attempt + 1, max_retries)
            sleep(wait)


def get_llm(model: str | None = None) -> LLM:
    from app.config import settings

    return GeminiLLM(settings.gemini_api_key, model or settings.llm_model, settings.llm_temperature)
