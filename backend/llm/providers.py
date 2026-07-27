"""Concrete LLM providers: local transformers, Ollama, HuggingFace Inference.

All three satisfy :class:`~backend.llm.base.LLMProvider`. The factory in
:mod:`backend.llm` probes them in order of preference and picks the first that
is actually usable, so the same code runs on a laptop with nothing installed and
on a workstation running Llama 3 under Ollama.
"""

from __future__ import annotations

import json
import threading
import time
from typing import Any, Iterator, Sequence

from backend.config.settings import LLMConfig
from backend.llm.base import GenerationResult, LLMError, Message, messages_to_prompt
from backend.utils.observability import get_logger

logger = get_logger(__name__)


# --------------------------------------------------------------------------- #
# Local transformers
# --------------------------------------------------------------------------- #
class TransformersProvider:
    """Runs a HuggingFace model locally, fully offline.

    Handles both architectures transparently:

    * **seq2seq** (FLAN-T5) — encoder-decoder, prompt goes to the encoder.
    * **causal** (Llama, Qwen, Phi) — decoder-only, prompt is a prefix that must
      be stripped from the output.

    The default ``google/flan-t5-base`` is small enough to run on CPU and is
    already cached in this environment, which makes it the reliable offline
    default — though its answers are noticeably weaker than a 7B+ model. Point
    ``llm.model_name`` at a larger local model, or run Ollama, for better output.
    """

    name = "transformers"

    def __init__(self, config: LLMConfig | None = None) -> None:
        self.config = config or LLMConfig()
        self.model = self.config.model_name
        self._model = None
        self._tokenizer = None
        self._is_seq2seq = True
        self._lock = threading.Lock()

    # ------------------------------------------------------------------ #
    def _load(self) -> None:
        if self._model is not None:
            return
        with self._lock:
            if self._model is not None:
                return
            from transformers import AutoConfig, AutoTokenizer

            logger.info("Loading local LLM %s", self.model)
            hf_config = AutoConfig.from_pretrained(self.model)
            self._is_seq2seq = bool(getattr(hf_config, "is_encoder_decoder", False))
            self._tokenizer = AutoTokenizer.from_pretrained(self.model)

            if self._is_seq2seq:
                from transformers import AutoModelForSeq2SeqLM

                self._model = AutoModelForSeq2SeqLM.from_pretrained(self.model)
            else:
                from transformers import AutoModelForCausalLM

                self._model = AutoModelForCausalLM.from_pretrained(self.model)
                if self._tokenizer.pad_token is None:
                    self._tokenizer.pad_token = self._tokenizer.eos_token
            self._model.eval()
            logger.info("Loaded %s (%s)", self.model,
                        "seq2seq" if self._is_seq2seq else "causal")

    def is_available(self) -> bool:
        try:
            self._load()
            return True
        except Exception as exc:  # noqa: BLE001
            logger.debug("Local transformers unavailable: %s", exc)
            return False

    # ------------------------------------------------------------------ #
    @property
    def max_input_tokens(self) -> int:
        """The model's real usable input length.

        Trusting ``config.context_window`` is a bug: FLAN-T5 reports 512 and
        produces garbage well before that if overfilled, while the config
        default is 4096. We take the model's own declared limit as the ceiling
        and only then subtract room for the completion.
        """
        self._load()
        declared = getattr(self._tokenizer, "model_max_length", None)
        # Tokenizers use a sentinel (~1e30) to mean "no limit".
        if not isinstance(declared, int) or declared > 1_000_000:
            declared = self.config.context_window
        limit = min(declared, self.config.context_window)
        if self._is_seq2seq:
            # Encoder-decoder models generate into a separate decoder, so the
            # whole encoder window is available for input.
            return max(128, limit)
        return max(128, limit - self.config.max_new_tokens)

    def _build_inputs(self, messages: Sequence[Message]):
        """Render messages using the model's chat template when it has one."""
        tokenizer = self._tokenizer
        if not self._is_seq2seq and getattr(tokenizer, "chat_template", None):
            text = tokenizer.apply_chat_template(
                [m.to_dict() for m in messages],
                tokenize=False,
                add_generation_prompt=True,
            )
        else:
            text = messages_to_prompt(messages)
        max_input = self.max_input_tokens
        encoded = tokenizer(text, return_tensors="pt", truncation=True,
                            max_length=max_input)
        if encoded["input_ids"].shape[1] >= max_input:
            logger.warning(
                "Prompt hit the %d-token input limit of %s and was truncated; "
                "reduce compression.max_context_chars or retrieval.final_k.",
                max_input, self.model,
            )
        return encoded, text

    def generate(self, messages: Sequence[Message], **overrides: Any) -> GenerationResult:
        start = time.perf_counter()
        try:
            self._load()
            import torch

            inputs, prompt_text = self._build_inputs(messages)
            temperature = float(overrides.get("temperature", self.config.temperature))
            max_new = int(overrides.get("max_new_tokens", self.config.max_new_tokens))

            kwargs: dict[str, Any] = {
                "max_new_tokens": max_new,
                # Greedy decoding at temperature 0 keeps grounded answers stable.
                "do_sample": temperature > 0.05,
            }
            if kwargs["do_sample"]:
                kwargs.update(temperature=temperature,
                              top_p=float(overrides.get("top_p", self.config.top_p)))

            with torch.no_grad():
                output = self._model.generate(**inputs, **kwargs)

            if self._is_seq2seq:
                text = self._tokenizer.decode(output[0], skip_special_tokens=True)
            else:
                # Decoder-only models echo the prompt; drop the input prefix.
                generated = output[0][inputs["input_ids"].shape[1]:]
                text = self._tokenizer.decode(generated, skip_special_tokens=True)

            return GenerationResult(
                text=text.strip(),
                provider=self.name,
                model=self.model,
                prompt_tokens=int(inputs["input_ids"].shape[1]),
                completion_tokens=int(output.shape[1]),
                latency_ms=round((time.perf_counter() - start) * 1000, 1),
            )
        except Exception as exc:  # noqa: BLE001
            logger.error("Local generation failed: %s", exc)
            return GenerationResult(
                text="", provider=self.name, model=self.model,
                latency_ms=round((time.perf_counter() - start) * 1000, 1),
                error=f"{type(exc).__name__}: {exc}",
            )

    def stream(self, messages: Sequence[Message], **overrides: Any) -> Iterator[str]:
        """Token streaming via ``TextIteratorStreamer``.

        Falls back to yielding the full completion at once if streaming is not
        supported by the installed transformers version.
        """
        try:
            self._load()
            from transformers import TextIteratorStreamer

            inputs, _ = self._build_inputs(messages)
            streamer = TextIteratorStreamer(
                self._tokenizer, skip_prompt=not self._is_seq2seq, skip_special_tokens=True
            )
            temperature = float(overrides.get("temperature", self.config.temperature))
            kwargs: dict[str, Any] = {
                **inputs,
                "max_new_tokens": int(overrides.get("max_new_tokens",
                                                    self.config.max_new_tokens)),
                "do_sample": temperature > 0.05,
                "streamer": streamer,
            }
            if kwargs["do_sample"]:
                kwargs["temperature"] = temperature

            thread = threading.Thread(target=self._model.generate, kwargs=kwargs, daemon=True)
            thread.start()
            for token in streamer:
                if token:
                    yield token
            thread.join(timeout=self.config.request_timeout_s)
        except Exception as exc:  # noqa: BLE001
            logger.warning("Streaming unavailable (%s); returning full completion.", exc)
            result = self.generate(messages, **overrides)
            if result.text:
                yield result.text


# --------------------------------------------------------------------------- #
# Extractive (no model)
# --------------------------------------------------------------------------- #
class ExtractiveProvider:
    """A provider that deliberately generates nothing.

    Selecting this makes the pipeline answer purely extractively, composing the
    response from the retrieved source sentences. Two reasons to want that:

    * **Memory.** No LLM is loaded, saving roughly a gigabyte, which is what
      allows the whole system to run inside a free 1 GB container.
    * **Guaranteed grounding.** Every sentence is verbatim from a source, so
      hallucination is structurally impossible.

    It reports ``error`` on every call, which is the signal the pipeline already
    uses to route to :class:`~backend.pipelines.extractive.ExtractiveAnswerer`.
    """

    name = "extractive"

    def __init__(self, config: LLMConfig | None = None) -> None:
        self.config = config or LLMConfig()
        self.model = "none (extractive)"

    def is_available(self) -> bool:
        return True

    def generate(self, messages: Sequence[Message], **overrides: Any) -> GenerationResult:
        return GenerationResult(
            text="", provider=self.name, model=self.model,
            error="extractive mode: generation intentionally disabled",
        )

    def stream(self, messages: Sequence[Message], **overrides: Any) -> Iterator[str]:
        return iter(())


# --------------------------------------------------------------------------- #
# Ollama
# --------------------------------------------------------------------------- #
class OllamaProvider:
    """Talks to a local Ollama daemon over HTTP.

    Deliberately uses plain ``requests`` rather than the ``ollama`` SDK so no
    extra dependency is required — the REST API is stable and tiny.
    """

    name = "ollama"

    def __init__(self, config: LLMConfig | None = None) -> None:
        self.config = config or LLMConfig()
        self.host = self.config.ollama_host.rstrip("/")
        self.model = self.config.ollama_model

    def is_available(self) -> bool:
        """Whether the daemon is up *and* the configured model is pulled."""
        try:
            import requests

            response = requests.get(f"{self.host}/api/tags", timeout=2.0)
            response.raise_for_status()
            models = {m.get("name", "") for m in response.json().get("models", [])}
            if not models:
                return False
            # Accept "llama3.1" matching "llama3.1:8b".
            base = self.model.split(":")[0]
            if not any(m == self.model or m.split(":")[0] == base for m in models):
                logger.warning("Ollama is running but '%s' is not pulled. Available: %s",
                               self.model, ", ".join(sorted(models)) or "none")
                return False
            return True
        except Exception:  # noqa: BLE001 - daemon absent is the normal case
            return False

    def _payload(self, messages: Sequence[Message], stream: bool,
                 overrides: dict[str, Any]) -> dict[str, Any]:
        return {
            "model": self.model,
            "messages": [m.to_dict() for m in messages],
            "stream": stream,
            "options": {
                "temperature": float(overrides.get("temperature", self.config.temperature)),
                "top_p": float(overrides.get("top_p", self.config.top_p)),
                "num_predict": int(overrides.get("max_new_tokens",
                                                 self.config.max_new_tokens)),
            },
        }

    def generate(self, messages: Sequence[Message], **overrides: Any) -> GenerationResult:
        start = time.perf_counter()
        try:
            import requests

            response = requests.post(
                f"{self.host}/api/chat",
                json=self._payload(messages, False, overrides),
                timeout=self.config.request_timeout_s,
            )
            response.raise_for_status()
            data = response.json()
            return GenerationResult(
                text=(data.get("message") or {}).get("content", "").strip(),
                provider=self.name,
                model=self.model,
                prompt_tokens=data.get("prompt_eval_count"),
                completion_tokens=data.get("eval_count"),
                latency_ms=round((time.perf_counter() - start) * 1000, 1),
            )
        except Exception as exc:  # noqa: BLE001
            logger.error("Ollama generation failed: %s", exc)
            return GenerationResult(
                text="", provider=self.name, model=self.model,
                latency_ms=round((time.perf_counter() - start) * 1000, 1),
                error=f"{type(exc).__name__}: {exc}",
            )

    def stream(self, messages: Sequence[Message], **overrides: Any) -> Iterator[str]:
        try:
            import requests

            with requests.post(
                f"{self.host}/api/chat",
                json=self._payload(messages, True, overrides),
                timeout=self.config.request_timeout_s,
                stream=True,
            ) as response:
                response.raise_for_status()
                for line in response.iter_lines():
                    if not line:
                        continue
                    try:
                        data = json.loads(line)
                    except json.JSONDecodeError:
                        continue
                    token = (data.get("message") or {}).get("content", "")
                    if token:
                        yield token
                    if data.get("done"):
                        break
        except Exception as exc:  # noqa: BLE001
            logger.error("Ollama streaming failed: %s", exc)
            raise LLMError(str(exc)) from exc


# --------------------------------------------------------------------------- #
# HuggingFace Inference endpoint
# --------------------------------------------------------------------------- #
class HFEndpointProvider:
    """The original project's backend, preserved as an opt-in provider.

    Requires ``HUGGINGFACEHUB_API_TOKEN`` and network access, so it is never
    selected by auto-detection — it must be requested explicitly via
    ``llm.provider = "hf_endpoint"``.
    """

    name = "hf_endpoint"

    def __init__(self, config: LLMConfig | None = None) -> None:
        self.config = config or LLMConfig()
        self.model = self.config.hf_repo_id
        self._client = None

    def _get_client(self):
        if self._client is None:
            import os

            from langchain_huggingface import ChatHuggingFace, HuggingFaceEndpoint

            token = os.environ.get("HUGGINGFACEHUB_API_TOKEN")
            if not token:
                raise LLMError("HUGGINGFACEHUB_API_TOKEN is not set.")
            endpoint = HuggingFaceEndpoint(
                repo_id=self.model,
                max_new_tokens=self.config.max_new_tokens,
                huggingfacehub_api_token=token,
                temperature=max(self.config.temperature, 0.01),
            )
            self._client = ChatHuggingFace(llm=endpoint)
        return self._client

    def is_available(self) -> bool:
        import os

        return bool(os.environ.get("HUGGINGFACEHUB_API_TOKEN"))

    def generate(self, messages: Sequence[Message], **overrides: Any) -> GenerationResult:
        start = time.perf_counter()
        try:
            from langchain_core.messages import (
                AIMessage,
                HumanMessage,
                SystemMessage,
            )

            mapping = {"system": SystemMessage, "user": HumanMessage, "assistant": AIMessage}
            payload = [mapping[m.role](content=m.content) for m in messages]
            response = self._get_client().invoke(payload)
            return GenerationResult(
                text=str(response.content).strip(),
                provider=self.name,
                model=self.model,
                latency_ms=round((time.perf_counter() - start) * 1000, 1),
            )
        except Exception as exc:  # noqa: BLE001
            logger.error("HF endpoint generation failed: %s", exc)
            return GenerationResult(
                text="", provider=self.name, model=self.model,
                latency_ms=round((time.perf_counter() - start) * 1000, 1),
                error=f"{type(exc).__name__}: {exc}",
            )

    def stream(self, messages: Sequence[Message], **overrides: Any) -> Iterator[str]:
        """The endpoint wrapper has no incremental API here; yield once."""
        result = self.generate(messages, **overrides)
        if result.text:
            yield result.text
