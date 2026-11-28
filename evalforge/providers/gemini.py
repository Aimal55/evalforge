import json
import time
from typing import Any

from ..config import GEMINI_API_KEY, GEMINI_MODEL


class GeminiProviderError(RuntimeError):
    def __init__(self, message: str, category: str = "provider_error") -> None:
        super().__init__(message)
        self.category = category


class GeminiProvider:
    def __init__(
        self,
        api_key: str | None = None,
        model: str | None = None,
        max_retries: int = 2,
    ) -> None:
        if api_key:
            self.api_key = api_key
        else:
            try:
                from ..config import BASE_DIR
                from ..storage.credentials import CredentialStore
                stored = CredentialStore(BASE_DIR).load()
                self.api_key = stored.get("gemini_api_key") or GEMINI_API_KEY
            except Exception:
                self.api_key = GEMINI_API_KEY
        self.model = model or GEMINI_MODEL
        self.max_retries = max_retries

    def require_configured(self) -> None:
        if not self.api_key:
            raise GeminiProviderError(
                "GEMINI_API_KEY is required. Set it in the environment or .env file.",
                "missing_credentials",
            )

    def generate_json(self, prompt: str, model: str | None = None) -> tuple[dict[str, Any], dict[str, Any]]:
        self.require_configured()
        try:
            from google import genai
            from google.genai import types
        except ImportError as exc:
            raise GeminiProviderError("google-genai is not installed", "missing_dependency") from exc

        selected_model = model or self.model
        client = genai.Client(api_key=self.api_key)
        last_error: Exception | None = None

        for attempt in range(self.max_retries + 1):
            started = time.perf_counter()
            try:
                response = client.models.generate_content(
                    model=selected_model,
                    contents=prompt,
                    config=types.GenerateContentConfig(response_mime_type="application/json"),
                )
                text = getattr(response, "text", None)
                if not text:
                    raise GeminiProviderError("Gemini returned an empty response", "invalid_response")
                try:
                    payload = json.loads(text)
                except json.JSONDecodeError as exc:
                    raise GeminiProviderError(
                        "Gemini returned malformed JSON", "malformed_response"
                    ) from exc

                usage = getattr(response, "usage_metadata", None)
                usage_payload: dict[str, Any] = {}
                if usage is not None:
                    usage_payload = {
                        "input_tokens": getattr(usage, "prompt_token_count", None),
                        "output_tokens": getattr(usage, "candidates_token_count", None),
                        "total_tokens": getattr(usage, "total_token_count", None),
                    }
                metadata = {
                    "latency_ms": round((time.perf_counter() - started) * 1000, 3),
                    "token_usage": usage_payload,
                    "model": selected_model,
                }
                return payload, metadata
            except GeminiProviderError:
                raise
            except Exception as exc:
                last_error = exc
                message = str(exc).lower()
                if any(word in message for word in ("api key", "unauthorized", "permission", "invalid model", "404")):
                    raise GeminiProviderError(str(exc), "provider_configuration") from exc
                if any(word in message for word in ("429", "resource exhausted", "quota", "rate limit")):
                    category = "quota_exhausted" if "quota" in message else "rate_limit"
                    if attempt >= self.max_retries:
                        raise GeminiProviderError(str(exc), category) from exc
                elif "timeout" in message:
                    if attempt >= self.max_retries:
                        raise GeminiProviderError(str(exc), "timeout") from exc
                elif attempt >= self.max_retries:
                    raise GeminiProviderError(str(exc), "network_error") from exc
                time.sleep(0.5 * (2 ** attempt))

        raise GeminiProviderError(str(last_error or "Unknown provider failure"), "provider_error")

    def generate_text(self, prompt: str, model: str | None = None) -> tuple[str, dict[str, Any]]:
        self.require_configured()
        try:
            from google import genai
            from google.genai import types
        except ImportError as exc:
            raise GeminiProviderError("google-genai is not installed", "missing_dependency") from exc

        selected_model = model or self.model
        client = genai.Client(api_key=self.api_key)
        started = time.perf_counter()
        try:
            response = client.models.generate_content(
                model=selected_model,
                contents=prompt,
                config=types.GenerateContentConfig(),
            )
            text = getattr(response, "text", None)
            if not text:
                raise GeminiProviderError("Gemini returned an empty response", "invalid_response")
            usage = getattr(response, "usage_metadata", None)
            usage_payload: dict[str, Any] = {}
            if usage is not None:
                usage_payload = {
                    "input_tokens": getattr(usage, "prompt_token_count", None),
                    "output_tokens": getattr(usage, "candidates_token_count", None),
                    "total_tokens": getattr(usage, "total_token_count", None),
                }
            return text.strip(), {
                "latency_ms": round((time.perf_counter() - started) * 1000, 3),
                "token_usage": usage_payload,
                "model": selected_model,
            }
        except GeminiProviderError:
            raise
        except Exception as exc:
            message = str(exc).lower()
            if any(word in message for word in ("429", "resource exhausted", "quota", "rate limit")):
                category = "quota_exhausted" if "quota" in message else "rate_limit"
            elif "timeout" in message:
                category = "timeout"
            elif any(word in message for word in ("api key", "unauthorized", "permission", "invalid model", "404")):
                category = "provider_configuration"
            else:
                category = "network_error"
            raise GeminiProviderError(str(exc), category) from exc

    def generate_text_langchain(self, prompt: str, model: str | None = None) -> tuple[str, dict[str, Any]]:
        self.require_configured()
        selected_model = model or self.model
        started = time.perf_counter()
        try:
            from langchain_google_genai import ChatGoogleGenerativeAI

            chat = ChatGoogleGenerativeAI(
                model=selected_model,
                google_api_key=self.api_key,
                temperature=0,
                timeout=60,
                max_retries=self.max_retries,
            )
            response = chat.invoke(prompt)
            text = str(response.content).strip()
            if not text:
                raise GeminiProviderError("Gemini returned an empty response", "invalid_response")
            usage_metadata = getattr(response, "usage_metadata", None) or {}
            return text, {
                "latency_ms": round((time.perf_counter() - started) * 1000, 3),
                "token_usage": {
                    "input_tokens": usage_metadata.get("input_tokens"),
                    "output_tokens": usage_metadata.get("output_tokens"),
                    "total_tokens": usage_metadata.get("total_tokens"),
                },
                "model": selected_model,
            }
        except GeminiProviderError:
            raise
        except Exception as exc:
            lowered = str(exc).lower()
            if any(word in lowered for word in ("429", "resource exhausted", "quota", "rate limit")):
                category = "quota_exhausted" if "quota" in lowered else "rate_limit"
            elif "timeout" in lowered:
                category = "timeout"
            elif any(word in lowered for word in ("api key", "unauthorized", "permission", "invalid model", "404")):
                category = "provider_configuration"
            else:
                category = "network_error"
            raise GeminiProviderError(str(exc), category) from exc
