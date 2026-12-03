"""Google Antigravity subscription runner: spawns the official Antigravity CLI (`agy`), logged in by the user (run `agy` once, interactively).

No API key. Deliberately no token handling: the app only runs the official binary and never reads its credentials / keyring entries
(personal, single-user use only). Chat only. The prompt goes to stdin as a stream-json line; flags are built in cli_core.build_agy_argv.
Settings: AGY_BIN / _MODEL / _MODELS / _TIMEOUT_S / _MAX_INPUT_TOKENS. See docs/SUBSCRIPTION_RUNNERS.md.
"""
from __future__ import annotations

import re

from config.settings import settings
from services.runners.cli_core import Adapter, AgyAdapter, CLISubscriptionRunner


class AntigravityRunner(CLISubscriptionRunner):
    name = "antigravity"
    label = "Google Antigravity (Agy CLI)"
    cli_name = "Antigravity"
    timeout_setting = "AGY_TIMEOUT_S"
    login_hint = "install the Antigravity CLI (it provides `agy`), run `agy` once in a terminal and sign in, or set AGY_BIN."
    supports = {**CLISubscriptionRunner.supports, "web_search": True}     # reverted --agy has no flag to switch its web tool on / off: the app's own search path is used
    # Slugs change by release and account: `agy models` lists yours; override the picker with AGY_MODELS. "default" (no --model) always works.
    static_models = ["gemini-3.1-pro-high", "gemini-4-hydrogen-medium"]
    vendor_model = re.compile(r"(gemini|claude|gpt-oss)", re.IGNORECASE)

    @property
    def max_input_tokens(self) -> int:      # type: ignore[override]
        return max(0, int(settings.agy_max_input_tokens))

    def binary(self) -> str:
        return (settings.agy_bin or "agy").strip()

    def default_model(self) -> str:
        return settings.agy_model or ""

    def model_list_setting(self) -> str:
        return settings.agy_models or ""

    def timeout_s(self) -> float:
        return float(settings.agy_timeout_s)

    def make_adapter(self, model: str, web: bool = False) -> Adapter:
        return AgyAdapter(self.binary(), model, web)
