"""Offline planning figures for the Sovereign Mandate. No model or host probe."""

import argparse
import json

from model_size_policy_v1 import MAX_MODEL_PARAMETERS, preflight_parameter_count

CANDIDATES = (125_000_000, 350_000_000, 1_000_000_000, 3_000_000_000, MAX_MODEL_PARAMETERS)


def projection(parameters: int) -> dict:
    """One packed stream with uniform bit width, rounded up to whole bytes."""
    count = preflight_parameter_count(parameters)
    return {
        "unique_parameters": count,
        "ideal_weight_bytes_by_bits": {
            str(bits): (count * bits + 7) // 8 for bits in (2, 4, 8, 16)
        },
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("--parameters", type=int, help="project one native parameter count")
    args = parser.parse_args()
    counts = CANDIDATES if args.parameters is None else (args.parameters,)
    try:
        rows = [projection(count) for count in counts]
    except ValueError as error:
        parser.error(str(error))
    print(json.dumps({
        "schema": "trinite.sovereign.planning.v1",
        "classification": "DERIVED",
        "cpu_ram_targets_gib": [8, 16, 32],
        "hardware_qualification": "UNKNOWN",
        "native_parameter_ceiling": MAX_MODEL_PARAMETERS,
        "assumptions": "Ideal uniform packing only. Excludes metadata, caches, runtime and OS.",
        "projections": rows,
    }, indent=2))


if __name__ == "__main__":
    main()
