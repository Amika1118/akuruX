import math
from numbers import Real


def validate_payload(payload):
    if not isinstance(payload, dict) or not isinstance(payload.get("records"), list):
        raise ValueError("Expected an object with a records list.")

    for index, record in enumerate(payload["records"]):
        if not isinstance(record, dict):
            raise ValueError(f"Record {index + 1} must be an object.")
        day = record.get("day")
        if isinstance(day, bool) or not isinstance(day, int) or not 1 <= day <= 31:
            raise ValueError(f"Record {index + 1} day must be an integer from 1 to 31.")

        values = record.get("values")
        if not isinstance(values, dict):
            raise ValueError(f"Record {index + 1} values must be an object.")
        for heading, value in values.items():
            if not isinstance(heading, str) or not heading.strip():
                raise ValueError(f"Record {index + 1} contains an empty or invalid heading.")
            try:
                finite = math.isfinite(value) if isinstance(value, Real) else False
            except OverflowError:
                finite = False
            if value is not None and (isinstance(value, bool) or not finite):
                raise ValueError(
                    f"Value for {heading!r} on day {day} must be a finite number or null."
                )

    return payload
