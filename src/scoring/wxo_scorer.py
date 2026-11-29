"""
watsonx Orchestrate runtime client for essay scoring.

Sends the assembled rubric + essay prompt to a deployed WXO agent via the
OpenAI-compatible chat/completions endpoint and returns the raw JSON string
produced by the Granite LLM.

Environment variables (all required when LLM_PROVIDER=watsonx_orchestrate):
    WXO_SERVICE_URL  — base URL of the WXO instance
                       Local:  http://localhost:4321
                       SaaS:   https://api.<region>.watson-orchestrate.cloud.ibm.com/instances/<ID>
    WXO_API_TOKEN    — bearer token (orchestrate env get-token)
    WXO_AGENT_ID     — UUID of the deployed essay-scorer agent
                       (orchestrate agents list -v → copy the `id` field)
"""
from __future__ import annotations

import json
import logging
import os
from typing import Any

import httpx
from dotenv import load_dotenv

load_dotenv()

logger = logging.getLogger(__name__)

_TIMEOUT_SECONDS = 120  # Granite via WXO may take longer than a direct API call


def _get_config() -> tuple[str, str, str]:
    """
    Read and validate the three required WXO env vars.

    Returns:
        (service_url, api_token, agent_id)

    Raises:
        ValueError: If any required variable is missing or still a placeholder.
    """
    service_url = os.getenv("WXO_SERVICE_URL", "")
    api_token = os.getenv("WXO_API_TOKEN", "")
    agent_id = os.getenv("WXO_AGENT_ID", "")

    missing: list[str] = []
    if not service_url:
        missing.append("WXO_SERVICE_URL")
    if not api_token or api_token == "your-wxo-bearer-token-here":
        missing.append("WXO_API_TOKEN")
    if not agent_id or agent_id == "your-essay-scorer-agent-id-here":
        missing.append("WXO_AGENT_ID")

    if missing:
        raise ValueError(
            f"watsonx Orchestrate provider requires these env vars to be set: "
            f"{', '.join(missing)}. "
            "See .env.example for instructions."
        )

    return service_url.rstrip("/"), api_token, agent_id


def call_wxo_agent(system_prompt: str, user_prompt: str) -> str:
    """
    Send a system + user message to the deployed WXO essay-scorer agent and
    return the agent's reply text (expected to be a raw JSON array string).

    Uses the OpenAI-compatible ``/orchestrate/{agent_id}/chat/completions``
    endpoint so the calling code handles the response identically to other
    LangChain-compatible providers.

    Args:
        system_prompt: The scoring instructions (role + rules).
        user_prompt:   The rubric + essay content block.

    Returns:
        Raw string from ``choices[0].message.content``.

    Raises:
        ValueError:  If WXO env vars are missing.
        RuntimeError: If the HTTP call fails or the response is unexpected.
    """
    service_url, api_token, agent_id = _get_config()

    url = f"{service_url}/api/v1/orchestrate/{agent_id}/chat/completions"
    headers = {
        "Authorization": f"Bearer {api_token}",
        "Content-Type": "application/json",
    }
    payload: dict[str, Any] = {
        "stream": False,
        "messages": [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt},
        ],
    }

    logger.info("Calling WXO agent at %s", url)
    try:
        with httpx.Client(timeout=_TIMEOUT_SECONDS) as client:
            response = client.post(url, headers=headers, json=payload)
    except httpx.RequestError as exc:
        raise RuntimeError(
            f"Network error calling watsonx Orchestrate agent: {exc}"
        ) from exc

    if response.status_code == 401:
        raise RuntimeError(
            "WXO returned 401 Unauthorized — your WXO_API_TOKEN has expired. "
            "Refresh it with: orchestrate env get-token"
        )

    if not response.is_success:
        raise RuntimeError(
            f"WXO agent call failed with HTTP {response.status_code}: "
            f"{response.text[:500]}"
        )

    try:
        body = response.json()
        content: str = body["choices"][0]["message"]["content"]
    except (KeyError, IndexError, json.JSONDecodeError) as exc:
        raise RuntimeError(
            f"Unexpected WXO response shape: {exc}\nBody: {response.text[:500]}"
        ) from exc

    logger.info("WXO agent replied (%d chars)", len(content))
    return content
