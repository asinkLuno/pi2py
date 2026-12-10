"""The example provider every runnable script here shares.

A models.json custom-provider entry: ``PI2PY_TEST_API_KEY`` turns the live
examples on, ``PI2PY_TEST_BASE_URL`` points them at a different deployment.
"""

import os

MODEL = "dots3-note-prev"
"""Model id inside :data:`PROVIDER`."""

PROVIDER: dict = {
    "id": "dianxian-note",
    "name": "Diandian Note Prev",
    "baseUrl": os.environ.get(
        "PI2PY_TEST_BASE_URL", "https://note3-prev-api.askdiandian.com/v1"
    ),
    "api": "openai-completions",
    "apiKey": os.environ.get("PI2PY_TEST_API_KEY", ""),
    "compat": {
        "supportsStore": False,
        "supportsDeveloperRole": False,
        "supportsReasoningEffort": False,
        "maxTokensField": "max_tokens",
    },
    "models": [
        {
            "id": MODEL,
            "name": "Dots3 Note Prev",
            "reasoning": True,
            "input": ["text"],
            "cost": {"input": 0, "output": 0, "cacheRead": 0, "cacheWrite": 0},
            "contextWindow": 128000,
            "maxTokens": 16384,
        }
    ],
}
