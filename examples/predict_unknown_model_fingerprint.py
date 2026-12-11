"""Collect behavioral fingerprints from an unknown model exposed by a relay.

Configure ``UNKNOWN_RELAY_*`` in ``.env`` (see ``.env.example``) or in your
shell environment, then run from the repository root::

    PYTHONPATH=src python examples/predict_unknown_model_fingerprint.py

The relay's advertised model name is stored as metadata only. The script does
not assume that name identifies the underlying model. Each selected probe is
sampled independently and saved under ``unknown_fingerprints/<relay>/<model>/``.
They are then jointly compared with the known reference library under
``fingerprints/`` using ``predict_distribution()``.
"""
from __future__ import annotations

import json
import os
import re
from pathlib import Path

from vestigia import (
    ObservedDistributionIdentification,
    create_fingerprint,
    get_request_params,
    predict_distribution,
)

REPOSITORY_ROOT = Path(__file__).resolve().parents[1]
FINGERPRINT_DIRECTORY = REPOSITORY_ROOT / "fingerprints"
# Existing, known-model reference fingerprints used by predict_distribution().
REFERENCE_FINGERPRINT_DIRECTORY = FINGERPRINT_DIRECTORY
# Keep newly collected unknown-model fingerprints out of the reference library;
# otherwise prediction would select the candidate itself with distance zero.
CANDIDATE_FINGERPRINT_DIRECTORY = REPOSITORY_ROOT / "unknown_fingerprints"

PROVIDER = "openai_compatible"
ENDPOINT: str | None = None  # Set only when the relay uses a non-standard route.

# Number of calls made for every probe. Increasing this usually improves the
# empirical distribution and stability estimate.
SAMPLE_COUNT = 15

# Multiple probe distributions are needed for model-level identification.
PROMPT_IDS = (
    "favorite_number",
    "project_success_score",
    "outdoor_trip_choice",
    "model_identity",
)


def load_dotenv_file(env_path: Path = REPOSITORY_ROOT / ".env") -> None:
    """Load key=value pairs from ``.env`` without overwriting existing env vars."""
    if not env_path.is_file():
        return
    try:
        from dotenv import load_dotenv
    except ImportError:
        for raw_line in env_path.read_text(encoding="utf-8").splitlines():
            line = raw_line.strip()
            if not line or line.startswith("#") or "=" not in line:
                continue
            key, _, value = line.partition("=")
            key = key.strip()
            value = value.strip().strip('"').strip("'")
            if key:
                os.environ.setdefault(key, value)
    else:
        load_dotenv(env_path, override=False)


def require_env(name: str) -> str:
    """Return a non-empty environment variable or raise a clear setup error."""
    value = os.getenv(name, "").strip()
    if not value:
        raise ValueError(
            f"environment variable {name!r} is not set; add it to .env or export it before running"
        )
    return value


def safe_path_component(value: str) -> str:
    """Convert relay/model names into one safe directory component."""
    safe = re.sub(r"[^A-Za-z0-9._-]+", "_", value.strip())
    return safe.strip("._") or "unknown"


def render_prediction_tables(
    result: ObservedDistributionIdentification, observed_distributions: list[dict[str, object]]
) -> None:
    """Render ``predict_distribution`` results as readable ASCII tables."""
    matches = result.matches
    distance_type = result.distance_type

    def print_table(headers: tuple[str, ...], rows: list[tuple[str, ...]]) -> None:
        widths = [
            max(len(header), *(len(row[index]) for row in rows))
            for index, header in enumerate(headers)
        ]
        separator = "+" + "+".join("-" * (width + 2) for width in widths) + "+"

        def format_row(row: tuple[str, ...]) -> str:
            return "| " + " | ".join(
                value.ljust(width) for value, width in zip(row, widths, strict=True)
            ) + " |"

        print(separator)
        print(format_row(headers))
        print(separator)
        for row in rows:
            print(format_row(row))
        print(separator)

    print("Observed features:", [item["prompt_id"] for item in observed_distributions])
    print(f"\nMatches (sorted by {distance_type} distance):")
    print_table(
        ("Rank", "Model", "Distance type", "Distance", "Relative score"),
        [
            (
                str(rank),
                match.model,
                match.distance_type,
                f"{match.distance:.4f}",
                f"{match.probability:.2%}",
            )
            for rank, match in enumerate(matches, start=1)
        ],
    )

    print("\nPer-feature distances used in each aggregate result:")
    print_table(
        ("Model", "Prompt", "Distance", "Parameters hash"),
        [
            (match.model, feature.prompt_id, f"{feature.distance:.4f}", feature.params_hash)
            for match in matches
            for feature in match.feature_matches
        ],
    )


def main() -> None:
    load_dotenv_file()

    relay_name = os.getenv("UNKNOWN_RELAY_NAME", "unknown-relay").strip() or "unknown-relay"
    base_url = require_env("UNKNOWN_RELAY_BASE_URL")
    api_key = require_env("UNKNOWN_RELAY_API_KEY")
    relay_model_name = require_env("UNKNOWN_RELAY_MODEL_NAME")
    request_param_preset = (
        os.getenv("UNKNOWN_RELAY_REQUEST_PARAM_PRESET", "standard_v1").strip() or "standard_v1"
    )

    output_directory = (
        CANDIDATE_FINGERPRINT_DIRECTORY
        / safe_path_component(relay_name)
        / safe_path_component(relay_model_name)
    )
    output_directory.mkdir(parents=True, exist_ok=True)

    observed_distributions: list[dict[str, object]] = []
    for prompt_id in PROMPT_IDS:
        print(
            "\nCollecting distribution:"
            f" relay={relay_name}"
            f" model={relay_model_name}"
            f" prompt_id={prompt_id}"
            f" preset={request_param_preset}"
        )
        fingerprint = create_fingerprint(
            base_url=base_url,
            api_key=api_key,
            model=relay_model_name,
            provider=PROVIDER,
            endpoint=ENDPOINT,
            prompt_id=prompt_id,
            variant_index=0,
            count=SAMPLE_COUNT,
            request_params=get_request_params(request_param_preset),
            output=output_directory,
        )
        observed_distributions.append(
            {
                "prompt_id": prompt_id,
                # An empty hash is a wildcard: compare with every saved
                # parameter configuration for this probe in the reference
                # library. The selected reference hash is reported in each
                # feature match.
                "params_hash": "",
                "values": list(fingerprint.values),
            }
        )
        print("Distribution:")
        print(json.dumps(fingerprint.distribution, ensure_ascii=False, indent=2))

    print(f"observed_distributions: {observed_distributions}")
    print(f"\nCandidate fingerprints saved under: {output_directory}")
    print(f"Comparing against reference library: {REFERENCE_FINGERPRINT_DIRECTORY}")

    # ``observed_distributions`` already has the exact input structure that
    # predict_distribution() requires: prompt_id, params_hash, and values.
    result = predict_distribution(
        observed_distributions,
        REFERENCE_FINGERPRINT_DIRECTORY,
        distance_type="total_variation",
        softmax_temperature=0.1,
    )
    render_prediction_tables(result, observed_distributions)


if __name__ == "__main__":
    main()
