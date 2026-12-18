"""
llm.py

A small client for the generator and claim-splitting steps: sends one
chat request to the OpenAI API and returns the model's JSON answer.
Uses only the standard library, like extraction/llm_label.py.
"""

import json
import os
import time
import urllib.error
import urllib.request

from pipeline import config  # loads .env, so OPENAI_API_KEY can live there

API_URL = "https://api.openai.com/v1/chat/completions"
DEFAULT_MODEL = config.OPENAI_MODEL


class LLM:
    """
    JSON-in, JSON-out access to an OpenAI chat model.

    Args:
        model (str): OpenAI model name.
        api_key (str, optional): Defaults to OPENAI_API_KEY (environment or .env).
        max_retries (int): Attempts on rate limits and server errors.
    """

    def __init__(self, model=None, api_key=None, max_retries=5):
        self.model = model or DEFAULT_MODEL
        self.api_key = api_key or os.environ.get("OPENAI_API_KEY")
        self.max_retries = max_retries
        if not self.api_key:
            raise RuntimeError("OPENAI_API_KEY is not set: add it to .env (see .env.example)")

    def json(self, system, user):
        """
        Ask the model and parse its JSON reply.

        Args:
            system (str): System prompt.
            user (str): User message.

        Returns:
            dict: The parsed JSON answer.
        """
        body = json.dumps({
            "model": self.model,
            "response_format": {"type": "json_object"},
            "messages": [{"role": "system", "content": system},
                         {"role": "user", "content": user}],
        }).encode("utf-8")
        request = urllib.request.Request(API_URL, data=body, headers={
            "Authorization": f"Bearer {self.api_key}", "Content-Type": "application/json"})

        for attempt in range(self.max_retries):
            try:
                with urllib.request.urlopen(request, timeout=120) as response:
                    reply = json.loads(response.read())
                return json.loads(reply["choices"][0]["message"]["content"])
            except urllib.error.HTTPError as err:
                # Retry rate limits and server errors; anything else is a real problem
                if err.code != 429 and err.code < 500 or attempt == self.max_retries - 1:
                    raise RuntimeError(f"API error {err.code}: {err.read().decode()[:300]}") from err
                time.sleep(float(err.headers.get("retry-after") or 2 ** (attempt + 1)))
            except (urllib.error.URLError, TimeoutError, json.JSONDecodeError):
                if attempt == self.max_retries - 1:
                    raise
                time.sleep(2 ** (attempt + 1))