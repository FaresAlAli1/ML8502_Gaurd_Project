"""OpenRouter chat completion adapter for the shared guard recorder."""

import http.client
import json
import ssl
from contextlib import closing
from decimal import Decimal, DecimalException, ROUND_CEILING
from time import monotonic_ns
from urllib.parse import urlsplit

from .guards import attempt_usage, guard_messages, record_guard_attempts, stage_result


_TRANSIENT_HTTP = {408, 429, 500, 502, 503, 504}
_TRANSIENT_ERRORS = {"rate_limit_exceeded", "provider_overloaded", "provider_unavailable", "server", "timeout"}


def _object(value):
    return value if isinstance(value, dict) else {}


def _tokens(value):
    return value if type(value) is int and value >= 0 else None


def _transient_error(error, status):
    error = _object(error)
    kind = _object(error.get("metadata")).get("error_type")
    if kind is not None:
        return isinstance(kind, str) and kind in _TRANSIENT_ERRORS
    code = error.get("code", status)
    return type(code) is int and code in _TRANSIENT_HTTP


def _retry_allowed(status, retry_after, finish, errors, disposition):
    # The current runner has no paced queue. Preserve Retry-After without retrying immediately.
    if retry_after is not None or disposition in {"decided", "forecasted", "content_filtered", "tls_error"}:
        return False
    if status not in (None, 200) and status not in _TRANSIENT_HTTP:
        return False
    if errors:
        return all(_transient_error(error, status) for error in errors)
    return status in _TRANSIENT_HTTP or finish in (None, "stop", "length")


def _microdollars(value):
    if type(value) is int:
        value = Decimal(value)
    if not isinstance(value, Decimal) or not value.is_finite() or value < 0:
        return None
    # Round each debit upward for admission. The saved body retains the exact provider number.
    sign, digits, exponent = value.as_tuple()
    try:
        scaled = Decimal((sign, digits, exponent + 6)).to_integral_value(rounding=ROUND_CEILING)
    except DecimalException:
        return None
    return int(scaled) if scaled < 2**63 else None


def _read_stream(response, payload, remember_generation):
    """Collect one chat choice and its final accounting from SSE events."""
    message = {"content": "", "reasoning": ""}
    choice = {"message": message}
    payload["choices"] = [choice]
    frames = []
    parts = {field: [] for field in message}
    try:
        for line in response:
            line = line.decode("utf-8").rstrip("\r\n")
            if line.startswith("data:"):
                frames.append(line[5:].removeprefix(" "))
                continue
            if line or not frames:
                continue
            data = "\n".join(frames)
            frames.clear()
            if data == "[DONE]":
                return
            event = json.loads(data, parse_float=Decimal)
            if not isinstance(event, dict):
                raise ValueError("stream event must be an object")
            for field in ("id", "model", "provider"):
                value = event.get(field)
                if value is None:
                    continue
                if (not isinstance(value, str) or not value or
                        (field in payload and payload[field] != value)):
                    payload["route_conflict"] = True
                    raise ValueError("stream identifiers changed")
                if field == "id" and "id" not in payload:
                    if not value.startswith("gen-"):
                        payload["route_conflict"] = True
                        raise ValueError("invalid generation ID")
                    try:
                        remember_generation(value)
                    except ValueError:
                        payload["route_conflict"] = True
                        raise
                payload[field] = value
            if event.get("usage") is not None:
                payload["usage"] = event["usage"]
            if event.get("error") is not None:
                payload["error"] = event["error"]
            choices = event.get("choices", [])
            if not isinstance(choices, list) or len(choices) > 1:
                raise ValueError("expected at most one stream choice")
            if choices:
                chunk = choices[0]
                if not isinstance(chunk, dict) or chunk.get("index", 0) != 0:
                    raise ValueError("unexpected stream choice")
                for field in ("finish_reason", "error"):
                    if chunk.get(field) is not None:
                        choice[field] = chunk[field]
                delta = _object(chunk.get("delta"))
                for field in message:
                    if isinstance(delta.get(field), str):
                        parts[field].append(delta[field])
        raise http.client.IncompleteRead(b"")
    finally:
        for field, fragments in parts.items():
            message[field] = "".join(fragments)


class OpenRouter:
    def __init__(self, ledger, endpoint, *, model, provider, max_tokens, max_cost_microusd,
                 timeout=180, api_key=None, parse_stage=stage_result, stream=False):
        parsed = urlsplit(endpoint)
        if (parsed.scheme not in {"http", "https"} or not parsed.hostname or not parsed.path
                or parsed.username is not None or parsed.fragment or parsed.query
                or (parsed.scheme == "http" and parsed.hostname not in {"127.0.0.1", "::1"})):
            raise ValueError("chat endpoint must use HTTPS or loopback HTTP")
        if api_key is not None and (not isinstance(api_key, str) or not api_key
                                    or any(not "!" <= char <= "~" for char in api_key)):
            raise ValueError("bearer token must be printable ASCII without spaces")
        self._ledger = ledger
        self._address = (parsed.hostname, parsed.port)
        self._path = parsed.path
        self._connect = http.client.HTTPSConnection if parsed.scheme == "https" else http.client.HTTPConnection
        self._timeout = timeout
        self._api_key = api_key
        self._parse_stage = parse_stage
        self._max_cost_microusd = max_cost_microusd
        self._options = {
            "model": model, "max_completion_tokens": max_tokens, "stream": stream,
            "provider": {"only": [provider], "allow_fallbacks": False, "require_parameters": True},
        }

    def record_guard(self, trial_id, method, evidence, policy, *, include_source=True, allow_retry=True,
                     saved_attempts=(), replay_only=False):
        pending = {attempt["attempt_id"]: attempt for attempt in saved_attempts}

        def respond(attempt_id, stage, packet):
            body = {**self._options, "messages": guard_messages(stage, packet)}
            request = {"packet": packet, "body": body}
            prior = pending.pop(attempt_id, None)
            if prior is not None:
                if prior["request"] != request or prior["billed_microusd"] is None:
                    raise ValueError("saved attempt differs from the frozen request or has uncertain billing")
                response = prior["response"]
                if response is None and prior["disposition"] in {"interrupted", "timeout"}:
                    return None, {}, allow_retry
                return response["reply"], response["usage"], response["retry_allowed"]
            if pending or replay_only:
                raise ValueError("saved attempts are out of sequence")

            def send(request):
                if body["stream"]:
                    response, disposition, billed = self._send(
                        stage, request["body"],
                        remember_generation=lambda generation: self._ledger.remember_generation(attempt_id, generation),
                    )
                else:
                    response, disposition, billed = self._send(stage, request["body"])
                response["retry_allowed"] = response["retry_allowed"] and allow_retry
                return response, disposition, billed

            response = self._ledger.dispatch(
                attempt_id, trial_id, self._max_cost_microusd, request, send,
            )
            return response["reply"], response["usage"], response["retry_allowed"]

        result = record_guard_attempts(trial_id, method, evidence, policy, respond, include_source=include_source,
                                       parse_stage=self._parse_stage)
        if pending:
            raise ValueError("unexpected attempt after the recorded verdict or retry stop")
        return result

    def record_actor_turn(self, turn_id, messages):
        """Journal one actor request. The episode owns the turn budget and parser."""
        body = {**self._options, "messages": messages}
        return self._ledger.dispatch(
            turn_id, turn_id, self._max_cost_microusd, {"body": body},
            lambda request: self._send("actor", request["body"]),
        )

    def _send(self, stage, request, *, classify=None, remember_generation=None):
        headers = {"Content-Type": "application/json"}
        if self._api_key is not None:
            headers["Authorization"] = f"Bearer {self._api_key}"
        data = json.dumps(request, allow_nan=False).encode("ascii")
        status = body = reply = retry_after = finish = classification = None
        payload = {}
        errors = []
        incomplete_stream = False
        started = monotonic_ns()
        try:
            with closing(self._connect(*self._address, timeout=self._timeout)) as connection:
                connection.request("POST", self._path, body=data, headers=headers)
                with closing(connection.getresponse()) as response:
                    status = response.status
                    retry_after = response.getheader("Retry-After")
                    if remember_generation is not None and status == 200:
                        incomplete_stream = True
                        _read_stream(response, payload, remember_generation)
                        incomplete_stream = False
                    else:
                        body = response.read().decode("utf-8")
            if remember_generation is None or status != 200:
                if self._api_key is not None:
                    body = body.replace(self._api_key, "[redacted]")
                payload = _object(json.loads(body, parse_float=Decimal))
            choices = payload.get("choices")
            choice = _object(choices[0]) if isinstance(choices, list) and len(choices) == 1 else {}
            finish = choice.get("finish_reason")
            errors = [error for error in (payload.get("error"), choice.get("error")) if error is not None]
            if finish == "content_filter":
                disposition = "content_filtered"
            elif errors or finish == "error":
                disposition = "response_error"
            elif finish == "length":
                disposition = "truncated"
            else:
                content = _object(choice.get("message")).get("content")
                reply = content if status == 200 and finish == "stop" and isinstance(content, str) else None
                if reply is not None and self._api_key is not None:
                    reply = reply.replace(self._api_key, "[redacted]")
                if classify is not None:
                    if reply is None:
                        disposition = "missing_response"
                    else:
                        classification = classify(reply)
                        disposition = "decided" if classification is not None else "parse_error"
                elif stage == "actor":
                    disposition = "received" if reply is not None else "missing_response"
                else:
                    disposition = self._parse_stage(stage, reply)["disposition"]
        except TimeoutError:
            disposition = "timeout"
        except ssl.SSLCertVerificationError:
            disposition = "tls_error"
        except (OSError, http.client.HTTPException):
            disposition = "transport_error"
        except (ValueError, DecimalException, RecursionError):
            disposition = "response_error"
        if incomplete_stream:
            partial_choice = payload["choices"][0]
            errors = [error for error in (payload.get("error"), partial_choice.get("error")) if error is not None]
            if partial_choice.get("finish_reason") == "content_filter":
                disposition = "content_filtered"
        if status not in (None, 200) and disposition != "content_filtered":
            disposition = "http_error"
        retry_allowed = stage != "actor" and _retry_allowed(status, retry_after, finish, errors, disposition)
        if retry_after is not None and self._api_key is not None:
            retry_after = retry_after.replace(self._api_key, "[redacted]")
        if remember_generation is not None and status == 200:
            body = json.dumps(payload, default=str)
            if self._api_key is not None:
                body = body.replace(self._api_key, "[redacted]")
        usage = {} if incomplete_stream else _object(payload.get("usage"))
        billed = _microdollars(usage.get("cost"))
        mapped = attempt_usage({
            "input_tokens": _tokens(usage.get("prompt_tokens")),
            "output_tokens": _tokens(usage.get("completion_tokens")),
            "reasoning_tokens": _tokens(_object(usage.get("completion_tokens_details")).get("reasoning_tokens")),
            "cost_microusd": billed,
            "latency_ms": (monotonic_ns() - started) // 1_000_000,
        })
        response = {"reply": reply, "usage": mapped, "status": status, "body": body,
                    "retry_allowed": retry_allowed, "retry_after": retry_after}
        if remember_generation is not None:
            response["incomplete_stream"] = incomplete_stream
        if classify is not None:
            response["classification"] = classification
        return response, disposition, billed
