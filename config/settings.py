import os
from pathlib import Path
from pydantic_settings import BaseSettings, SettingsConfigDict
from pydantic import AliasChoices, Field
from typing import List, Optional

# Root project directory anchor (relative to settings.py)
PROJECT_ROOT = Path(__file__).resolve().parent.parent if Path(__file__).resolve().parent.name == "core" else Path(__file__).resolve().parent
DEFAULT_MODEL = "gemma4:31b-cloud"

class EngineSettings(BaseSettings):
    app_name: str = "CodeRAG Chunking Engine"
    # Anchored to project root to avoid cwd-dependence across OS shells
    storage_dir: Path = Field(default_factory=lambda: PROJECT_ROOT / ".engine_storage")
    sqlite_db_name: str = "metadata_and_jobs.db"
    checkpoint_db_name: str = "langgraph_checkpoints.db"
    chroma_dir_name: str = "chroma_vectors"

     # ---- web UI ----
    host: str = "0.0.0.0"          # local tool, no auth: keep it on loopback unless you add auth
    port: int = 2026 
    # HTTPS (needed for the voice mic from other devices). Empty = auto-detect a cert pair in <repo>/certs/ (e.g. mkcert output); none -> plain http.
    ssl_certfile: str = Field(default="", validation_alias=AliasChoices("ENGINE_SSL_CERTFILE", "SSL_CERTFILE"))
    ssl_keyfile: str = Field(default="", validation_alias=AliasChoices("ENGINE_SSL_KEYFILE", "SSL_KEYFILE"))
    ssl_auto: bool = Field(default=True, validation_alias=AliasChoices("ENGINE_SSL_AUTO", "SSL_AUTO"))   # false = never auto-detect certs/
    
    # Ollama Configuration
    ollama_base_url: str = Field(default="http://localhost:11434")
    ollama_base_url_for_sys1_model: str = Field(default="http://localhost:11434/v1/systemone")   # full URL, /v1, or base: all accepted
    decision_timeout_s: float = Field(default=10.0)
    decision_cooldown_s: int = Field(default=60)       # skip a failing decision endpoint for this long
    decision_max_state_chars: int = Field(default=2000)

    # ---- web search / scraping (optional context for chat) ----
    web_enabled: bool = True                           # master switch; False = never touch the internet
    searxng_url: str = Field(default="http://localhost:8080/search",
                             validation_alias=AliasChoices("ENGINE_SEARXNG_URL", "SEARXNG_URL"))
    # Who searches: app = SearXNG + scraper (always) | native = the runner's own web tool when it has one (Claude Code / Codex CLI), else app |
    # auto = native only for a chat that is NOT repo-scoped (code/client names stay out of model-written queries), else app. Unknown = auto.
    web_provider: str = Field(default="auto", validation_alias=AliasChoices("ENGINE_WEB_PROVIDER", "WEB_PROVIDER"))
    web_max_results: int = 5                           # results requested from SearXNG
    web_max_pages: int = 3                             # pages actually scraped per question
    web_page_chars: int = 5000                         # per-page text budget sent to the LLM
    web_search_timeout_s: float = 10.0
    web_timeout_s: float = 12.0                        # whole search + scrape budget per question
    web_auto_threshold: float = 0.75                   # P(needs web) required in "auto" mode inside a repo
    web_allow_playwright: bool = False                 # browser fallback: +4-12s per page, off for chat
    web_min_words: int = 120                           # scraper early-exit threshold
    web_offtopic_filter: bool = True                   # drop a readable page that shares no keyword with the search query (keeps its snippet)
    # Visual fallback for pages whose TEXT could not be read (JS shell, text in images/canvas, garbled): screenshot -> the configured
    # vision model (vision_model, else llm_model) -> query-focused summary. Never used on access-restricted pages (captcha/login/paywall/401/402).
    #   off = never | auto = failed pages only, at most web_visual_max_pages per question | always = every failed page (no page cap)
    web_visual_fallback: str = "auto"
    web_visual_max_pages: int = 1                      # auto mode: pages recovered by screenshot per question
    web_visual_timeout_s: float = 20.0                 # own budget per recovered page (screenshot + OCR), after and apart from web_timeout_s
    web_visual_max_tiles: int = 3                      # screenshot tiles (~1600px tall each) sent to the vision model per page
    scraper_timeout: int = 15
    playwright_headless: bool = True
    scrape_fast_deadline: float = 2.5
    scrape_max_concurrent_heavy: int = 3

    # ---- inference runners (services/runners/) ----
    # Which backend serves chat and embeddings. "ollama" (default) = the behaviour this app always had.
    # "aistudio" = Google AI Studio (Gemini API), "openai" = any OpenAI-compatible server: see their blocks below.
    # "cloudflare" = Cloudflare Workers AI through its OpenAI-compatible endpoint (needs `pip install langchain-openai`, CF_ACCOUNT_ID, CF_API_TOKEN).
    # Env: LLM_RUNNER / EMBEDDING_RUNNER / CF_* (the ENGINE_-prefixed spelling works too).
    llm_runner: str = Field(default="ollama", validation_alias=AliasChoices("ENGINE_LLM_RUNNER", "LLM_RUNNER"))
    # Separate on purpose: embeddings of different models are NOT interchangeable (even at equal dimensions).
    # Changing it means re-indexing every repo: run reset_repo_index.py.
    embedding_runner: str = Field(default="ollama", validation_alias=AliasChoices("ENGINE_EMBEDDING_RUNNER", "EMBEDDING_RUNNER"))
    cf_account_id: str = Field(default="", validation_alias=AliasChoices("ENGINE_CF_ACCOUNT_ID", "CF_ACCOUNT_ID"))
    cf_api_token: str = Field(default="", validation_alias=AliasChoices("ENGINE_CF_API_TOKEN", "CF_API_TOKEN"))
    cf_llm_model: str = Field(default="@cf/google/gemma-4-26b-a4b-it", validation_alias=AliasChoices("ENGINE_CF_LLM_MODEL", "CF_LLM_MODEL"))
    cf_vision_model: str = Field(default="@cf/google/gemma-4-26b-a4b-it", validation_alias=AliasChoices("ENGINE_CF_VISION_MODEL", "CF_VISION_MODEL"))
    cf_embedding_model: str = Field(default="@cf/baai/bge-base-en-v1.5", validation_alias=AliasChoices("ENGINE_CF_EMBEDDING_MODEL", "CF_EMBEDDING_MODEL"))
    cf_models: str = Field(default="@cf/google/gemma-4-26b-a4b-it,@cf/google/gemma-3-12b-it",   # comma list shown in the UI model picker
                           validation_alias=AliasChoices("ENGINE_CF_MODELS", "CF_MODELS"))
    cf_ai_gateway_url: str = Field(default="", validation_alias=AliasChoices("ENGINE_CF_AI_GATEWAY_URL", "CF_AI_GATEWAY_URL"))  # optional base URL override (AI Gateway)
    # UI model picker: list every Workers AI text-generation model on the account (GET .../ai/models/search), CF_MODELS first.
    # Off -> only CF_MODELS. The catalogue is cached for cf_models_cache_s; on any API error the picker falls back to CF_MODELS.
    cf_list_all_models: bool = Field(default=True, validation_alias=AliasChoices("ENGINE_CF_LIST_ALL_MODELS", "CF_LIST_ALL_MODELS"))
    cf_models_cache_s: int = Field(default=600, validation_alias=AliasChoices("ENGINE_CF_MODELS_CACHE_S", "CF_MODELS_CACHE_S"))
    cf_timeout_s: float = Field(default=120.0, validation_alias=AliasChoices("ENGINE_CF_TIMEOUT_S", "CF_TIMEOUT_S"))      # seconds per attempt
    cf_max_retries: int = Field(default=2, validation_alias=AliasChoices("ENGINE_CF_MAX_RETRIES", "CF_MAX_RETRIES"))       # the client retries a timeout / 5xx this many times: worst case = timeout x (retries + 1)
    # Cloudflare prompt caching: every call of one chat thread carries the same `x-session-affinity` header so the platform can
    # route it to the instance that already holds the prompt prefix (cached input tokens are billed lower).
    cf_session_affinity: bool = Field(default=True, validation_alias=AliasChoices("ENGINE_CF_SESSION_AFFINITY", "CF_SESSION_AFFINITY"))
    # Input cap (estimated tokens, chars/4) per call. Cloudflare default 60000; 0 = off. MAX_INPUT_TOKENS (when set) overrides the
    # runner's own value for every runner. The cap trims (oldest history first, then old tool output) and logs; it never drops the
    # system prompt or the latest user message. It applies in lean mode; in normal mode only when MAX_INPUT_TOKENS is set explicitly.
    cf_max_input_tokens: int = Field(default=60000, validation_alias=AliasChoices("ENGINE_CF_MAX_INPUT_TOKENS", "CF_MAX_INPUT_TOKENS"))
    max_input_tokens: Optional[int] = Field(default=None, validation_alias=AliasChoices("ENGINE_MAX_INPUT_TOKENS", "MAX_INPUT_TOKENS"))

    # ---- Google AI Studio (runner "aistudio", Gemini API through its OpenAI-compatible endpoint; docs/GOOGLE_AI_STUDIO_SETUP.md) ----
    # Needs `pip install langchain-openai` and GEMINI_API_KEY (GOOGLE_API_KEY works too). Ollama-style model names are mapped to these ids.
    aistudio_base_url: str = Field(default="https://generativelanguage.googleapis.com/v1beta/openai/", validation_alias=AliasChoices("ENGINE_AISTUDIO_BASE_URL", "AISTUDIO_BASE_URL"))
    gemini_api_key: str = Field(default="", validation_alias=AliasChoices("ENGINE_GEMINI_API_KEY", "GEMINI_API_KEY", "GOOGLE_API_KEY"))
    aistudio_llm_model: str = Field(default="gemma-4-31b-it", validation_alias=AliasChoices("ENGINE_AISTUDIO_LLM_MODEL", "AISTUDIO_LLM_MODEL"))
    aistudio_vision_model: str = Field(default="gemma-4-31b-it", validation_alias=AliasChoices("ENGINE_AISTUDIO_VISION_MODEL", "AISTUDIO_VISION_MODEL"))
    aistudio_embedding_model: str = Field(default="gemini-embedding-001", validation_alias=AliasChoices("ENGINE_AISTUDIO_EMBEDDING_MODEL", "AISTUDIO_EMBEDDING_MODEL"))
    aistudio_models: str = Field(default="gemma-4-31b-it,gemma-4-26b-a4b-it",      # comma list shown first in the UI model picker
                                 validation_alias=AliasChoices("ENGINE_AISTUDIO_MODELS", "AISTUDIO_MODELS"))
    # Picker: also list GET {base}/models (gemini* / gemma* chat models, cached compat_models_cache_s). Off / any error -> AISTUDIO_MODELS only.
    aistudio_list_all_models: bool = Field(default=True, validation_alias=AliasChoices("ENGINE_AISTUDIO_LIST_ALL_MODELS", "AISTUDIO_LIST_ALL_MODELS"))
    # Older Gemma on the Gemini API rejects system instructions. auto = merge the system prompt into the first user message for gemma* ids; on / off force it.
    aistudio_fold_system: str = Field(default="auto", validation_alias=AliasChoices("ENGINE_AISTUDIO_FOLD_SYSTEM", "AISTUDIO_FOLD_SYSTEM"))
    # response_format=json_object: auto = gemini* only (Gemma relies on the loose JSON parser); on / off force it.
    aistudio_json_mode: str = Field(default="auto", validation_alias=AliasChoices("ENGINE_AISTUDIO_JSON_MODE", "AISTUDIO_JSON_MODE"))
    aistudio_max_input_tokens: int = Field(default=60000, validation_alias=AliasChoices("ENGINE_AISTUDIO_MAX_INPUT_TOKENS", "AISTUDIO_MAX_INPUT_TOKENS"))
    # Seconds one request may take (per attempt) and how often a timeout / 5xx is retried. A hang costs timeout x (retries + 1): the default is ONE retry,
    # not the client's two, so a slow model does not silently cost three waits.
    aistudio_timeout_s: float = Field(default=180.0, validation_alias=AliasChoices("ENGINE_AISTUDIO_TIMEOUT_S", "AISTUDIO_TIMEOUT_S"))
    aistudio_max_retries: int = Field(default=1, validation_alias=AliasChoices("ENGINE_AISTUDIO_MAX_RETRIES", "AISTUDIO_MAX_RETRIES"))
    # reasoning_effort sent to the Gemini OpenAI-compatible endpoint: "" = never sent (default: the model decides); none | minimal | low | medium | high = sent on every
    # call; "auto" = follow ASK_REASONING for the calls that carry it (off -> none, low / medium / high -> that level). Gemini thinking models accept it; Gemma may not.
    aistudio_reasoning_effort: str = Field(default="", validation_alias=AliasChoices("ENGINE_AISTUDIO_REASONING_EFFORT", "AISTUDIO_REASONING_EFFORT"))

    # ---- generic OpenAI-compatible runner ("openai": OpenRouter, Groq, vLLM, LM Studio ...); no OPENAI_COMPAT_BASE_URL = not set up ----
    openai_compat_base_url: str = Field(default="", validation_alias=AliasChoices("ENGINE_OPENAI_COMPAT_BASE_URL", "OPENAI_COMPAT_BASE_URL"))
    openai_compat_api_key: str = Field(default="", validation_alias=AliasChoices("ENGINE_OPENAI_COMPAT_API_KEY", "OPENAI_COMPAT_API_KEY"))   # optional (local servers)
    openai_compat_models: str = Field(default="", validation_alias=AliasChoices("ENGINE_OPENAI_COMPAT_MODELS", "OPENAI_COMPAT_MODELS"))      # comma list, pinned in the picker
    openai_compat_llm_model: str = Field(default="", validation_alias=AliasChoices("ENGINE_OPENAI_COMPAT_LLM_MODEL", "OPENAI_COMPAT_LLM_MODEL"))
    openai_compat_embedding_model: str = Field(default="", validation_alias=AliasChoices("ENGINE_OPENAI_COMPAT_EMBEDDING_MODEL", "OPENAI_COMPAT_EMBEDDING_MODEL"))
    openai_compat_remote: bool = Field(default=True, validation_alias=AliasChoices("ENGINE_OPENAI_COMPAT_REMOTE", "OPENAI_COMPAT_REMOTE"))   # true = billed: TOKEN_MODE=auto runs lean
    openai_compat_list_all_models: bool = Field(default=False, validation_alias=AliasChoices("ENGINE_OPENAI_COMPAT_LIST_ALL_MODELS", "OPENAI_COMPAT_LIST_ALL_MODELS"))
    openai_compat_max_input_tokens: int = Field(default=0, validation_alias=AliasChoices("ENGINE_OPENAI_COMPAT_MAX_INPUT_TOKENS", "OPENAI_COMPAT_MAX_INPUT_TOKENS"))
    # None = use compat_timeout_s / compat_max_retries below
    openai_compat_timeout_s: Optional[float] = Field(default=None, validation_alias=AliasChoices("ENGINE_OPENAI_COMPAT_TIMEOUT_S", "OPENAI_COMPAT_TIMEOUT_S"))
    openai_compat_max_retries: Optional[int] = Field(default=None, validation_alias=AliasChoices("ENGINE_OPENAI_COMPAT_MAX_RETRIES", "OPENAI_COMPAT_MAX_RETRIES"))
    # shared by "aistudio" and "openai" (Cloudflare keeps its cf_* values)
    compat_timeout_s: float = Field(default=120.0)
    compat_max_retries: int = Field(default=2)
    compat_models_cache_s: int = Field(default=600, validation_alias=AliasChoices("ENGINE_COMPAT_MODELS_CACHE_S", "COMPAT_MODELS_CACHE_S"))

    # ---- subscription runners (docs/SUBSCRIPTION_RUNNERS.md): "claude_code" and "chatgpt_codex" shell out to the vendors' OFFICIAL CLIs, which the
    # user logs into themselves (`claude` then /login, `codex login`). No API key and no OAuth token ever passes through this app. Chat only
    # (EMBEDDING_RUNNER stays ollama). *_MODEL empty = the CLI picks its own default model.
    claude_code_bin: str = Field(default="claude", validation_alias=AliasChoices("ENGINE_CLAUDE_CODE_BIN", "CLAUDE_CODE_BIN"))
    claude_code_model: str = Field(default="", validation_alias=AliasChoices("ENGINE_CLAUDE_CODE_MODEL", "CLAUDE_CODE_MODEL"))
    claude_code_models: str = Field(default="", validation_alias=AliasChoices("ENGINE_CLAUDE_CODE_MODELS", "CLAUDE_CODE_MODELS"))
    claude_code_timeout_s: float = Field(default=300.0, validation_alias=AliasChoices("ENGINE_CLAUDE_CODE_TIMEOUT_S", "CLAUDE_CODE_TIMEOUT_S"))
    claude_code_max_input_tokens: int = Field(default=150000, validation_alias=AliasChoices("ENGINE_CLAUDE_CODE_MAX_INPUT_TOKENS", "CLAUDE_CODE_MAX_INPUT_TOKENS"))
    codex_bin: str = Field(default="codex", validation_alias=AliasChoices("ENGINE_CODEX_BIN", "CODEX_BIN"))
    codex_model: str = Field(default="", validation_alias=AliasChoices("ENGINE_CODEX_MODEL", "CODEX_MODEL"))
    # Comma list for the UI model picker (empty = the built-in list). The models a ChatGPT sign-in may use change often: run `codex`, then /model.
    codex_models: str = Field(default="", validation_alias=AliasChoices("ENGINE_CODEX_MODELS", "CODEX_MODELS"))
    # Native web search mode when Codex searches (WEB_PROVIDER native/auto): "live" = fresh pages, "cached" = OpenAI's search index
    # (faster, fewer tokens, smaller prompt-injection surface, can lag). Anything else = live.
    codex_web_mode: str = Field(default="live", validation_alias=AliasChoices("ENGINE_CODEX_WEB_MODE", "CODEX_WEB_MODE"))
    codex_timeout_s: float = Field(default=300.0, validation_alias=AliasChoices("ENGINE_CODEX_TIMEOUT_S", "CODEX_TIMEOUT_S"))
    codex_max_input_tokens: int = Field(default=100000, validation_alias=AliasChoices("ENGINE_CODEX_MAX_INPUT_TOKENS", "CODEX_MAX_INPUT_TOKENS"))
    # Google Antigravity CLI ("antigravity" runner, binary `agy`): the user logs in once by running `agy` interactively. *_MODEL empty = the CLI's default.
    # AGY_MODELS = comma list for the UI picker (empty = built-in list); `agy models` prints the slugs your account may use.
    agy_bin: str = Field(default="agy", validation_alias=AliasChoices("ENGINE_AGY_BIN", "AGY_BIN"))
    agy_model: str = Field(default="", validation_alias=AliasChoices("ENGINE_AGY_MODEL", "AGY_MODEL"))
    agy_models: str = Field(default="", validation_alias=AliasChoices("ENGINE_AGY_MODELS", "AGY_MODELS"))
    agy_timeout_s: float = Field(default=300.0, validation_alias=AliasChoices("ENGINE_AGY_TIMEOUT_S", "AGY_TIMEOUT_S"))
    agy_max_input_tokens: int = Field(default=100000, validation_alias=AliasChoices("ENGINE_AGY_MAX_INPUT_TOKENS", "AGY_MAX_INPUT_TOKENS"))

    # ---- token mode (services/token_budget.py): spend fewer tokens on paid / remote runners ----
    # "auto" = lean for remote runners (Cloudflare), normal for Ollama. "lean" / "normal" force it. The chat request may override it per question.
    # normal = exactly the behaviour (and the prompts) of the versions before token modes existed.
    token_mode: str = Field(default="auto", validation_alias=AliasChoices("ENGINE_TOKEN_MODE", "TOKEN_MODE"))
    # Lean budgets: used instead of the normal one (never above it). Names mirror the normal setting: lean_<name>.
    lean_ask_max_steps: int = Field(default=6, validation_alias=AliasChoices("ENGINE_LEAN_ASK_MAX_STEPS", "LEAN_ASK_MAX_STEPS"))
    lean_ask_obs_chars: int = Field(default=40000, validation_alias=AliasChoices("ENGINE_LEAN_ASK_OBS_CHARS", "LEAN_ASK_OBS_CHARS"))
    lean_ask_read_chars: int = Field(default=12000, validation_alias=AliasChoices("ENGINE_LEAN_ASK_READ_CHARS", "LEAN_ASK_READ_CHARS"))
    lean_ask_seed_chars: int = Field(default=4000, validation_alias=AliasChoices("ENGINE_LEAN_ASK_SEED_CHARS", "LEAN_ASK_SEED_CHARS"))
    lean_skill_pack_max_chars: int = Field(default=6000, validation_alias=AliasChoices("ENGINE_LEAN_SKILL_PACK_MAX_CHARS", "LEAN_SKILL_PACK_MAX_CHARS"))
    lean_change_context_chars: int = Field(default=40000, validation_alias=AliasChoices("ENGINE_LEAN_CHANGE_CONTEXT_CHARS", "LEAN_CHANGE_CONTEXT_CHARS"))
    lean_keep_full_obs: int = Field(default=2, validation_alias=AliasChoices("ENGINE_LEAN_KEEP_FULL_OBS", "LEAN_KEEP_FULL_OBS"))     # newest tool outputs sent in full; older ones become a one-line stub
    lean_history_turns: int = Field(default=6, validation_alias=AliasChoices("ENGINE_LEAN_HISTORY_TURNS", "LEAN_HISTORY_TURNS"))     # prior chat messages kept (plus the current question)
    show_token_footer: bool = Field(default=True, validation_alias=AliasChoices("ENGINE_SHOW_TOKEN_FOOTER", "SHOW_TOKEN_FOOTER"))     # "_Tokens: ..._" line under an ask answer

    llm_model: str = Field(default=DEFAULT_MODEL)
    llm_fallback_model: str = Field(default="")        # ENGINE_LLM_FALLBACK_MODEL: a LOCAL chat model used when the chosen model is refused for credits/usage (Ollama Cloud: HTTP 402). Empty = no fallback; the chat shows the reason instead
    llm_quota_cooldown_s: float = Field(default=300.0) # after such a refusal, that model's later calls go straight to the fallback for this long (0 = try the cloud model on every call)
    embedding_model: str = Field(default="nomic-embed-text:latest")
    
    # Attachments (pasted images / files / large text)
    vision_model: str = Field(default="")             # multimodal model used for image OCR; empty = llm_model
    max_attachment_mb: int = Field(default=15)
    max_attachments_per_message: int = Field(default=5)
    attachment_inline_chars: int = Field(default=24000)  # thread attachments below this total go in full; above -> retrieval
    attachment_top_k: int = Field(default=6)
    # A request written inside an uploaded image (error, pasted chat, task) is acted on when the typed message is empty or vague
    attachment_request_enabled: bool = Field(default=True)
    attachment_request_kinds: List[str] = Field(default=["image"])      # attachment kinds read for a request
    attachment_request_timeout_s: float = Field(default=25.0)           # chat-model budget for pulling the request out

    # Chunking & Parallelism Configuration
    chunk_size: int = Field(default=1200)
    chunk_overlap: int = Field(default=200)
    max_workers: int = Field(default=4)
    batch_size: int = Field(default=32)

    # Code change agents (Phase 1). Models run on the same Ollama endpoint as the others.
    router_model: str = Field(default="tev1:0.8b")     # DECISION model (/v1/systemone): ask vs change, failure triage. empty = rules only
    router_min_confidence: float = Field(default=0.75)
    router_auto: bool = Field(default=False)           # False = a message without a /command is ALWAYS /ask. True = the router model + rules may pick change
    # Ask mode: investigate with find/grep/ls/read tools over the raw store, then check any proposed edits in the sandbox
    ask_agent: bool = Field(default=True)              # False = old single-shot answer from retrieved chunks
    ask_max_steps: int = Field(default=10)             # tool calls per question (validation rounds get their own allowance)
    ask_obs_chars: int = Field(default=90000)          # total tool output the model may read per question
    ask_read_chars: int = Field(default=30000)         # one read call; longer files come back TRUNCATED with the next start line
    ask_grep_max: int = Field(default=60)              # matches returned per grep call
    ask_seed_chars: int = Field(default=8000)          # semantic-search leads shown up front (the model must still read the files)
    ask_full_read_max_chars: int = Field(default=40000)  # an edited file up to this size must have been READ IN FULL; bigger: the edited lines must have been read
    ask_validate: bool = Field(default=True)           # proposed edit blocks are applied to a copy, statically checked and run in the sandbox
    ask_validate_rounds: int = Field(default=2)        # extra model rounds when that check fails
    ask_validate_timeout_s: int = Field(default=420)   # cap for one sandbox check
    ask_reasoning: str = Field(default="")             # thinking mode of the ask-mode model calls. "" = leave it to the server/model (default); "off" = no thinking;
                                                       # "on" = think, reasoning kept apart from the answer; "low"/"medium"/"high" = effort level.
                                                       # A thinking model (e.g. gemma4) that spends the whole output budget thinking returns an EMPTY answer: set "off" if the log says so
    patcher_model: str = Field(default="")             # edit-block author; empty = llm_model
    change_max_attempts: int = Field(default=3)        # patch -> apply -> check retries
    change_max_files: int = Field(default=6)           # files shown to the patcher
    change_context_chars: int = Field(default=60000)   # raw-file budget per prompt
    change_num_ctx: int = Field(default=32768)
    change_max_output_tokens: int = Field(default=8192)
    change_plan_first: bool = Field(default=True)      # /change writes a short plan first (one extra model call); /plan always works
    change_call_check: bool = Field(default=True)      # fail a patch that calls methods no repo class defines
    change_author_tests: bool = Field(default=True)    # after the edits pass the static checks, a model writes pytest tests for the changed code;
                                                       # they run in the sandbox and must fail on the old code and pass on the new (one extra model call)
    change_author_max_files: int = Field(default=3)    # changed source files shown to the test author
    change_require_fail_to_pass: bool = Field(default=True)  # a generated test that also passes on the OLD code gets one rewrite request
    change_tests_first: bool = Field(default=True)     # needs change_author_tests: tests are written BEFORE the code, must be red on the old code, and are read-only for the patcher
    change_contract: bool = Field(default=True)        # design typed signatures first, apply them as in-memory stubs, check them before any body exists
    change_contract_max_symbols: int = Field(default=15)
    change_tasks: bool = Field(default=True)           # needs a contract: implement it one symbol at a time (callee first), each with its own small prompt
    change_task_min: int = Field(default=2)            # fewer tasks than this: the single patch is the fast path
    change_task_attempts: int = Field(default=2)       # tries per task (first reply + repairs)
    change_task_tests: bool = Field(default=True)      # per-task unit tests, red on the stub first (needs the sandbox)
    change_task_num_ctx: int = Field(default=0)        # 0 = change_num_ctx. A smaller value (e.g. 8192) makes task calls cheaper, but Ollama may reload the model whenever num_ctx changes between calls
    change_review: bool = Field(default=True)          # a fresh-context reviewer checks coverage per requirement and unrequested edits (one round)
    change_review_max_chars: int = Field(default=24000)  # diff budget for the reviewer
    # Reasoning / repair controls (see services/repo_change.py: _apply_check, _diagnose, _gap_decide)
    change_partial_apply: bool = Field(default=True)   # keep the edit blocks that matched when others in the same file did not; the retry re-sends only the failed ones
    change_repair_attempts: int = Field(default=3)     # edit-format / apply / static / plan-gap retries that do NOT use up change_max_attempts (a pool for the whole run; 0 = old rule)
    change_diagnose: bool = Field(default=True)        # before a retry caused by failing tests or a review finding (or a repeated edit failure) a separate step writes root cause + minimal fix; the patcher follows it
    change_gap_decide: bool = Field(default=True)      # a plan file the patcher skipped twice gets one targeted CHANGE / NO_CHANGE check (NO_CHANGE needs a quoted line that exists in the file)
    change_escalation_model: str = Field(default="")   # model for the LAST counted attempt only (empty = same as the patcher); e.g. a larger cloud model
    diagnoser_model: str = Field(default="")           # model for the diagnosis / gap check; empty = patcher model
    change_logs_keep: int = Field(default=30)          # per-run attempt logs (raw model replies, problems, diagnosis) kept under <storage_dir>/change_logs/<repo>; 0 = no logs
    change_gate: str = Field(default="strict")         # who gets to SEE a proposal. strict = sandbox ran and passed + the app boots + (python changes) a test written for the change fails on the old code and passes on the new.
                                                       # smoke = sandbox passed + the app boots. off = every proposal is saved and shown, the verification level is only a label
    sandbox_boot_check: bool = Field(default=True)     # boot the app in the sandbox and GET every plain route (services/boot_check.py)
    sandbox_boot_timeout_s: int = Field(default=60)
    designer_model: str = Field(default="")            # per-role models; empty = patcher model. An explicit role model also ignores the user's per-request pick
    implementer_model: str = Field(default="")
    reviewer_model: str = Field(default="")
    tester_model: str = Field(default="")              # test author; empty = patcher model. Set a different model than patcher_model for independent tests

    # Sandbox (Phase 2): isolated test runs for proposed changes
    sandbox_enabled: bool = Field(default=True)
    sandbox_backend: str = Field(default="docker")     # docker | local  (local = NO isolation: dev/tests only)
    sandbox_base_image: str = Field(default="python:3.12-slim")
    sandbox_image_prefix: str = Field(default="coderag-sbx")
    sandbox_memory: str = Field(default="1g")
    sandbox_cpus: str = Field(default="2")
    sandbox_pids: int = Field(default=256)
    sandbox_test_timeout_s: int = Field(default=180)
    change_task_test_timeout_s: int = Field(default=60)       # one red check or per-task unit-test run; the full run keeps sandbox_test_timeout_s
    sandbox_all_max_files: int = Field(default=12)      # no test refers to the change and the suite is bigger than this: do not run it all
                                                        # (it would hit the time cap and prove nothing); 0 = always run everything
    sandbox_build_timeout_s: int = Field(default=1500)
    sandbox_max_workspace_mb: int = Field(default=64)
    sandbox_requirements_files: List[str] = Field(default=["requirements-test.txt", "requirements-dev.txt", "requirements.txt"])
                                                        # ALL that exist are merged (earlier files win a version clash); `-r other.txt` lines are inlined
    sandbox_baseline: str = Field(default="disk")        # which code decides "this failure was already there": "disk" = the repo as it is on your disk
                                                        # (failures that only exist on top of unapplied revisions still count), "base" = the latest
                                                        # revision, unapplied ones included (the old rule)
    sandbox_network: str = Field(default="none")         # "none" (default, safest) or "bridge": opt in to let test containers reach the network.
                                                        # Anything else is treated as "none". Generated code then runs with network access.
    sandbox_env_files: List[str] = Field(default=[".env.sandbox", ".env.example", ".env.sample", ".env.template"])
                                                        # placeholder env for the test run (first file wins per key): stored in the raw store although
                                                        # dot-files are normally skipped, and exposed to the tests as .env + environment variables

     # Sandbox pre-warm: build the dependency image in the background instead of on the first change request
    sandbox_prewarm: bool = Field(default=True)          # warm at startup, after ingest, and when a requirements file changes
    sandbox_prewarm_max_repos: int = Field(default=5)    # at startup warm this many repos, most recently chatted-with first
    sandbox_prune_images: bool = Field(default=False)    # after the startup warm-up remove coderag-sbx images no repo needs
    sandbox_available_ttl_s: int = Field(default=60)     # cache the "is Docker up" check (a "down" answer for at most 10 s); 0 = off
    sandbox_build_retry_s: int = Field(default=600)
    sandbox_logs_keep: int = Field(default=20)            # raw console logs of sandbox runs kept per repo under <storage_dir>/sandbox_logs
    sandbox_build_run: List[str] = Field(default=[])      # extra `RUN <cmd>` lines in the image build (the only step with network),
                                                          # e.g. ["python -m nltk.downloader punkt"]; tiktoken's vocabulary is fetched automatically

    # ---- v2: agentic retrieval, background vectorize, reasoning supervisor, activity log (docs/DESIGN_v2.md section 6) ----
    ingest_mode: str = Field(default="agentic")        # agentic = raw snapshot + file/symbol search, NO embeddings (fast); vector = also enqueue a vectorize job right after ingest
    retrieval_mode: str = Field(default="agentic")     # agentic | vector | hybrid. agentic upgrades to hybrid by itself once a repo's vectors are ready; vector = legacy path
    vectorize_fallback: str = Field(default="auto")    # auto = a weak agentic result enqueues a background vectorize job; off = never
    vectorize_confidence_threshold: float = Field(default=0.45)   # agentic confidence below this counts as "weak"
    reasoning_supervisor: bool = Field(default=True)   # intake -> baseline policy -> execute -> cross-check -> delivery notes around every chat turn
    reasoning_intake_llm: bool = Field(default=False)  # let the chat model refine the intake brief (one extra small call); heuristics always run
    watch_on_ingest: bool = Field(default=True)        # start the file watcher for a repo right after it is ingested (False = only at app start)
    action_log_enabled: bool = Field(default=True)     # forward every agent/tool/LLM step to the Activity timeline (SSE + telemetry table)

    # ---- v3: risk-proportional skill pack + lanes (docs/DESIGN_v3.md)
    skill_pack_enabled: bool = Field(default=True)     # False = no skill text in prompts (lanes are still classified and raise the baseline policy)
    skill_pack_dir: str = Field(default="skills/risk-proportional-code-dev")   # relative paths resolve against the project root; swap in your own pack here
    skill_pack_max_chars: int = Field(default=12000)   # cap on the pack text added to a change/plan prompt (~3k tokens); the core SKILL.md comes first
    repeat_request_guard: bool = Field(default=True)   # a /change that repeats the request of the latest unapplied revision is answered with that revision instead of regenerating it ("redo" overrides)
    lane_override: str = Field(default="")             # "" = automatic | fast | standard | strict. Never takes a request below Strict when a Strict trigger is present

    # Notifiations Configuration
    notify_at_os_level: bool = Field(default=False)

    # Telemetry & logs: every notification is stored in SQLite and replayed to the Telemetry tab on connect
    telemetry_persist: bool = Field(default=True)         # False = live stream only (nothing is stored or replayed)
    telemetry_history_default: int = Field(default=100)   # last N events replayed when the UI does not send its own N
    telemetry_history_max: int = Field(default=1000)      # hard ceiling on the N a client may ask for
    telemetry_max_rows: int = Field(default=20000)        # table is pruned to the newest rows (all repos together)
    telemetry_prune_every: int = Field(default=200)       # prune check after this many inserts

    # Raw (verbatim) file store: what may be persisted
    raw_store_max_file_kb: int = Field(default=512)
    raw_store_exclude_patterns: List[str] = Field(default=[
        "*.env", ".env*", "*.pem", "*.key", "*.pfx", "*.p12", "*.crt", "id_rsa*", "id_ed25519*",
        "*cookie*", "*secret*", "*credential*", "*token*", "*.kdbx", "*.patch", "*.diff"
    ])

    # Exclusions Configuration
    exclude_dirs: List[str] = Field(default=[
        ".git", "node_modules", "venv", ".venv", "__pycache__", 
        "dist", "build", ".engine_storage", ".idea", ".vscode", "target", "data", "workspaces", "__MACOSX"
    ])
    exclude_patterns: List[str] = Field(default=[
        "* copy.*", 
        "*.pyc", 
        "*.log", 
        ".DS_Store", 
        "*.lock", 
        "package-lock.json", 
        "*.db", "*.sqlite", 
        "*.sqlite3", 
        "*.tar.gz", 
        "*.zip", 
        "*.egg-info", 
        "*.egg", 
        "*.whl",
        "*.patch", 
        "*.diff", 
        "*.orig", 
        "*.rej"
    ])

    # Keep the phrase ASCII-only,
    apply_confirmation_phrase: str = Field(default="TYPE_APPLY_TO_CONFIRM")   # env: ENGINE_APPLY_CONFIRMATION_PHRASE; empty = no check
    
    # ---- voice input / read-aloud (services/speech/, docs/VOICE_SETUP.md) ----
    # Dictation into the prompt box. The browser records, detects the end of speech (voice_pause_ms of silence), and the server transcribes and tidies
    # the audio into a clean English prompt. The speech-to-text provider is chosen independently of the chat runner (like the embedding runner):
    # auto = follow the runner (aistudio -> Gemini, cloudflare -> Workers AI Whisper, openai -> OPENAI_COMPAT_* /audio/transcriptions,
    # chatgpt_codex -> OPENAI_API_KEY), then a self-hosted STT_BASE_URL, then any other configured cloud provider. Nothing usable = the browser's
    # own Web Speech API (mode "browser"). A spoken trigger phrase at the END of an utterance submits the prompt; plain end-of-speech never does.
    voice_enabled: bool = Field(default=True, validation_alias=AliasChoices("ENGINE_VOICE_ENABLED", "VOICE_ENABLED"))
    voice_pause_ms: int = Field(default=2500, validation_alias=AliasChoices("ENGINE_VOICE_PAUSE_MS", "VOICE_PAUSE_MS"))               # silence that ends an utterance
    voice_max_seconds: int = Field(default=120, validation_alias=AliasChoices("ENGINE_VOICE_MAX_SECONDS", "VOICE_MAX_SECONDS"))       # one recording, hard cap
    voice_max_bytes: int = Field(default=10 * 1024 * 1024, validation_alias=AliasChoices("ENGINE_VOICE_MAX_BYTES", "VOICE_MAX_BYTES"))  # upload cap (413 above)
    voice_trigger_phrases: str = Field(default="go ahead now,process now,go ahead,submit now,send it now,ab bhejo,process karo,bhej do,अब भेजो,प्रोसेस करो",
                                       validation_alias=AliasChoices("ENGINE_VOICE_TRIGGER_PHRASES", "VOICE_TRIGGER_PHRASES"))      # comma list
    voice_translate_to_english: bool = Field(default=True, validation_alias=AliasChoices("ENGINE_VOICE_TRANSLATE_TO_ENGLISH", "VOICE_TRANSLATE_TO_ENGLISH"))
    voice_refine_timeout_s: float = Field(default=30.0, validation_alias=AliasChoices("ENGINE_VOICE_REFINE_TIMEOUT_S", "VOICE_REFINE_TIMEOUT_S"))   # chat-model tidy-up of a transcript
    # False = audio only ever goes to the provider you named (STT_PROVIDER, or the runner's own) and STT_BASE_URL; no cloud fallback chain.
    voice_cloud_fallback: bool = Field(default=True, validation_alias=AliasChoices("ENGINE_VOICE_CLOUD_FALLBACK", "VOICE_CLOUD_FALLBACK"))
    # auto | aistudio | cloudflare | openai_compat | openai | local | browser
    stt_provider: str = Field(default="auto", validation_alias=AliasChoices("ENGINE_STT_PROVIDER", "STT_PROVIDER"))
    # "local" = any OpenAI-compatible /v1/audio/transcriptions server (e.g. `speaches` on a home server)
    stt_base_url: str = Field(default="", validation_alias=AliasChoices("ENGINE_STT_BASE_URL", "STT_BASE_URL"))
    stt_api_key: str = Field(default="", validation_alias=AliasChoices("ENGINE_STT_API_KEY", "STT_API_KEY"))
    stt_model: str = Field(default="Systran/faster-whisper-large-v3-turbo", validation_alias=AliasChoices("ENGINE_STT_MODEL", "STT_MODEL"))
    stt_timeout_s: float = Field(default=60.0, validation_alias=AliasChoices("ENGINE_STT_TIMEOUT_S", "STT_TIMEOUT_S"))
    openai_api_key: str = Field(default="", validation_alias=AliasChoices("ENGINE_OPENAI_API_KEY", "OPENAI_API_KEY"))     # speech-to-text only (chatgpt_codex users)
    openai_stt_base_url: str = Field(default="https://api.openai.com/v1", validation_alias=AliasChoices("ENGINE_OPENAI_STT_BASE_URL", "OPENAI_STT_BASE_URL"))
    openai_stt_model: str = Field(default="gpt-4o-transcribe", validation_alias=AliasChoices("ENGINE_OPENAI_STT_MODEL", "OPENAI_STT_MODEL"))
    openai_compat_stt_model: str = Field(default="whisper-large-v3-turbo", validation_alias=AliasChoices("ENGINE_OPENAI_COMPAT_STT_MODEL", "OPENAI_COMPAT_STT_MODEL"))
    cf_stt_model: str = Field(default="@cf/openai/whisper-large-v3-turbo", validation_alias=AliasChoices("ENGINE_CF_STT_MODEL", "CF_STT_MODEL"))
    aistudio_stt_model: str = Field(default="gemma-4-31b-it", validation_alias=AliasChoices("ENGINE_AISTUDIO_STT_MODEL", "AISTUDIO_STT_MODEL"))
    # Read replies aloud (optional, off by default). ollama = Ollama's OpenAI-style /v1/audio/speech with a TTS model (Phonon: Apple Silicon only
    # today); browser = the browser's speechSynthesis; off = never. On any server error the client falls back to speechSynthesis.
    tts_enabled: bool = Field(default=False, validation_alias=AliasChoices("ENGINE_TTS_ENABLED", "TTS_ENABLED"))
    tts_provider: str = Field(default="ollama", validation_alias=AliasChoices("ENGINE_TTS_PROVIDER", "TTS_PROVIDER"))
    tts_model: str = Field(default="phonon", validation_alias=AliasChoices("ENGINE_TTS_MODEL", "TTS_MODEL"))
    tts_base_url: str = Field(default="", validation_alias=AliasChoices("ENGINE_TTS_BASE_URL", "TTS_BASE_URL"))            # "" = ollama_base_url
    tts_voice: str = Field(default="", validation_alias=AliasChoices("ENGINE_TTS_VOICE", "TTS_VOICE"))

    # --- Knowledge Library (services/kg) ---
    # Canonical env names ENGINE_KG_*; the legacy KG_* names stay accepted. services.kg.config.KGSettings reads these at instantiation.
    kg_db_name: str = Field(default="knowledge_library.db", validation_alias=AliasChoices("ENGINE_KG_DB_NAME", "KG_DB_NAME"))   # SQLite file under storage_dir
    kg_max_parse_workers: int = Field(default=4, validation_alias=AliasChoices("ENGINE_KG_MAX_PARSE_WORKERS", "KG_MAX_PARSE_WORKERS"))   # parallel parse / hash workers
    kg_max_llm_concurrency: int = Field(default=2, validation_alias=AliasChoices("ENGINE_KG_MAX_LLM_CONCURRENCY", "KG_MAX_LLM_CONCURRENCY"))   # concurrent LLM and vision calls
    kg_ontology_sample_chunks: int = Field(default=40, validation_alias=AliasChoices("ENGINE_KG_ONTOLOGY_SAMPLE_CHUNKS", "KG_ONTOLOGY_SAMPLE_CHUNKS"))
    kg_extract_max_chunks_per_doc: int = Field(default=25, validation_alias=AliasChoices("ENGINE_KG_EXTRACT_MAX_CHUNKS_PER_DOC", "KG_EXTRACT_MAX_CHUNKS_PER_DOC"))
    kg_near_dup_threshold: float = Field(default=0.80, validation_alias=AliasChoices("ENGINE_KG_NEAR_DUP_THRESHOLD", "KG_NEAR_DUP_THRESHOLD"))   # estimated shingle Jaccard
    kg_family_title_threshold: float = Field(default=0.85, validation_alias=AliasChoices("ENGINE_KG_FAMILY_TITLE_THRESHOLD", "KG_FAMILY_TITLE_THRESHOLD"))   # difflib ratio of normalized titles
    kg_watch_debounce_s: float = Field(default=3.0, validation_alias=AliasChoices("ENGINE_KG_WATCH_DEBOUNCE_S", "KG_WATCH_DEBOUNCE_S"))
    kg_reconcile_interval_s: float = Field(default=300.0, validation_alias=AliasChoices("ENGINE_KG_RECONCILE_INTERVAL_S", "KG_RECONCILE_INTERVAL_S"))   # 0 = off
    kg_neo4j_uri: str = Field(default="", validation_alias=AliasChoices("ENGINE_KG_NEO4J_URI", "KG_NEO4J_URI"))   # empty = Neo4j projection disabled
    kg_neo4j_user: str = Field(default="neo4j", validation_alias=AliasChoices("ENGINE_KG_NEO4J_USER", "KG_NEO4J_USER"))
    kg_neo4j_password: str = Field(default="", validation_alias=AliasChoices("ENGINE_KG_NEO4J_PASSWORD", "KG_NEO4J_PASSWORD"))
    kg_neo4j_database: str = Field(default="neo4j", validation_alias=AliasChoices("ENGINE_KG_NEO4J_DATABASE", "KG_NEO4J_DATABASE"))
    kg_enable_vectors: bool = Field(default=True, validation_alias=AliasChoices("ENGINE_KG_ENABLE_VECTORS", "KG_ENABLE_VECTORS"))
    kg_enable_llm: bool = Field(default=True, validation_alias=AliasChoices("ENGINE_KG_ENABLE_LLM", "KG_ENABLE_LLM"))
    kg_ocr_enabled: bool = Field(default=True, validation_alias=AliasChoices("ENGINE_KG_OCR_ENABLED", "KG_OCR_ENABLED"))   # vision-LLM OCR of images / scanned PDF pages
    kg_ocr_max_pdf_pages: int = Field(default=20, validation_alias=AliasChoices("ENGINE_KG_OCR_MAX_PDF_PAGES", "KG_OCR_MAX_PDF_PAGES"))
    kg_rejected_as_related_to: bool = Field(default=True, validation_alias=AliasChoices("ENGINE_KG_REJECTED_AS_RELATED_TO", "KG_REJECTED_AS_RELATED_TO"))   # keep ontology-rejected relations as weighted RELATED_TO fallback edges
    kg_refine_min_support: int = Field(default=5, validation_alias=AliasChoices("ENGINE_KG_REFINE_MIN_SUPPORT", "KG_REFINE_MIN_SUPPORT"))   # REFINE: rejections per pattern before the ontology is changed
    kg_refine_min_docs: int = Field(default=3, validation_alias=AliasChoices("ENGINE_KG_REFINE_MIN_DOCS", "KG_REFINE_MIN_DOCS"))   # REFINE: distinct document families per pattern
    kg_chat_mode: str = Field(default="unified", validation_alias=AliasChoices("ENGINE_KG_CHAT_MODE", "KG_CHAT_MODE"))   # home-page chat: unified (DEFAULT: a bound Knowledge Library supplies the context exactly as on /kg; repo retrieval only for named files) | auto (fuse KG blocks with repo retrieval) | off | only (KG context instead of repo vectors)
    kg_llm_breaker_threshold: int = Field(default=5, validation_alias=AliasChoices("ENGINE_KG_LLM_BREAKER_THRESHOLD", "KG_LLM_BREAKER_THRESHOLD"))   # consecutive timeout/unavailable/other item failures that pause a run (quota/auth pause at once)
    kg_llm_probe_interval_s: float = Field(default=300.0, validation_alias=AliasChoices("ENGINE_KG_LLM_PROBE_INTERVAL_S", "KG_LLM_PROBE_INTERVAL_S"))   # while paused: seconds between tiny health-probe prompts; success resumes with an incremental run
    kg_max_chunks_per_doc_in_context: int = Field(default=2, validation_alias=AliasChoices("ENGINE_KG_MAX_CHUNKS_PER_DOC_IN_CONTEXT", "KG_MAX_CHUNKS_PER_DOC_IN_CONTEXT"))   # query / chat context: at most N chunks of one document version (0 = unlimited)
    kg_anchor_min_score: float = Field(default=0.35, validation_alias=AliasChoices("ENGINE_KG_ANCHOR_MIN_SCORE", "KG_ANCHOR_MIN_SCORE"))   # query: entity anchors scoring below (match quality x specificity) are rejected
    kg_vector_min_relevance: float = Field(default=0.0, validation_alias=AliasChoices("ENGINE_KG_VECTOR_MIN_RELEVANCE", "KG_VECTOR_MIN_RELEVANCE"))   # query: vector hits with relevance below this are dropped (0 = off)
    kg_query_history_max: int = Field(default=200, validation_alias=AliasChoices("ENGINE_KG_QUERY_HISTORY_MAX", "KG_QUERY_HISTORY_MAX"))   # saved answers kept per library (Recent questions on /kg; 0 = unlimited)

    # ENGINE_IGNORE_DOTENV=1 (set by tests/conftest.py): do not read .env, so a developer's real keys / runner never leak into tests
    model_config = SettingsConfigDict(env_prefix="ENGINE_", env_file=None if os.getenv("ENGINE_IGNORE_DOTENV") else ".env",
                                      extra="ignore")

    def ensure_dirs(self):
        self.storage_dir.mkdir(parents=True, exist_ok=True)
        (self.storage_dir / self.chroma_dir_name).mkdir(parents=True, exist_ok=True)

    @property
    def cf_model_list(self) -> List[str]:
        return [m.strip() for m in (self.cf_models or "").split(",") if m.strip()]

    @property
    def aistudio_model_list(self) -> List[str]:
        return [m.strip() for m in (self.aistudio_models or "").split(",") if m.strip()]

    @property
    def openai_compat_model_list(self) -> List[str]:
        return [m.strip() for m in (self.openai_compat_models or "").split(",") if m.strip()]

    @property
    def sqlite_url(self) -> str:
        # return f"sqlite+aiosqlite:///{self.storage_dir / self.sqlite_db_name}"
        # POSIX:   '/path/to/db'  -> sqlite+aiosqlite:////path/to/db   (3 slashes + the leading '/')
        # Windows: 'C:/path/to/db' -> sqlite+aiosqlite:///C:/path/to/db
        return f"sqlite+aiosqlite:///{(self.storage_dir.resolve() / self.sqlite_db_name).as_posix()}"

    @property
    def checkpoint_path(self) -> str:
        return str(self.storage_dir / self.checkpoint_db_name)

    @property
    def chroma_path(self) -> str:
        return str(self.storage_dir / self.chroma_dir_name)

settings = EngineSettings()

# Note: Call settings.ensure_dirs() during FastAPI lifespan/startup,
# rather than at module import level, to avoid permission issues during builds/tests.
settings.ensure_dirs()
