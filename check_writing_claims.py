"""Check manuscript claim values against their named result files and comparison arms."""

import argparse
from decimal import Decimal, InvalidOperation, ROUND_HALF_UP
from functools import cache
import json
from pathlib import Path


PROJECT = Path(__file__).resolve().parent
REGISTER = PROJECT / "writing_claims.json"


@cache
def read_result(source):
    return json.loads((PROJECT / source).read_text(encoding="utf-8"), parse_float=Decimal)


def audit_claim(claim_id, claim):
    """Return specific stale or missing fields without changing any files."""
    try:
        result = read_result(claim["source"])
    except (OSError, ValueError) as error:
        return [f"{claim_id}: could not load {claim['source']}: {error}"]

    issues = []
    for field in claim["fields"]:
        path = " → ".join(map(str, field["path"]))
        value = result
        try:
            for key in field["path"]:
                value = value[key]
        except (KeyError, IndexError, TypeError):
            issues.append(f"{claim_id}: missing {path}")
            continue
        expected = field["expected"]
        if isinstance(expected, str):
            digits = Decimal(expected).as_tuple().exponent
            precision = Decimal(1).scaleb(digits)
            try:
                value = (Decimal(value) * field.get("scale", 1)).quantize(precision, rounding=ROUND_HALF_UP)
            except (TypeError, ValueError, InvalidOperation):
                issues.append(f"{claim_id}: {path}: expected a number, found {value!r}")
                continue
            expected = Decimal(expected)
        if value != expected:
            issues.append(f"{claim_id}: {path}: expected {expected}, found {value}")
    return issues


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("ids", nargs="*", help="claim IDs to check, defaults to all registered claims")
    args = parser.parse_args()
    claims = json.loads(REGISTER.read_text(encoding="utf-8"))
    for claim_id in args.ids:
        if claim_id not in claims:
            parser.error(f"unknown claim {claim_id!r}. Available: {', '.join(claims)}")

    errors = 0
    for claim_id in args.ids or claims:
        claim = claims[claim_id]
        issues = audit_claim(claim_id, claim)
        errors += len(issues)
        if issues:
            print("\n".join(issues))
        else:
            print(f"{claim_id}: {len(claim['fields'])} fields match {claim['source']}")
    return int(errors > 0)


if __name__ == "__main__":
    raise SystemExit(main())
