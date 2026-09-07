from typing import Any

from openai.types.responses import ResponseInputItemParam


def response_to_dict(item: Any) -> dict:
    # Handle different input types more robustly
    if isinstance(item, dict):
        return item
    elif hasattr(item, 'model_dump'):
        # Replay SDK objects with API field names (e.g. async, not async_).
        # Do not invent optional fields absent from the original response.
        return item.model_dump(by_alias=True, exclude_unset=True)
    elif hasattr(item, '__dict__'):
        return vars(item)
    elif hasattr(item, '__iter__') and not isinstance(item, str):
        return dict(item)
    else:
        raise ValueError(f"Cannot convert item to dict: {item}")


def string_to_user_message(message: str) -> ResponseInputItemParam:
    return {
        "role": "user",
        "type": "message",
        "content": [
            {
                "type": "input_text",
                "text": message
            }
        ]
    }


def merge_dicts(base: dict, overrides: dict) -> dict:
    merged = dict(base)
    for key, value in overrides.items():
        if isinstance(value, dict) and isinstance(merged.get(key), dict):
            merged[key] = merge_dicts(merged[key], value)
        else:
            merged[key] = value
    return merged
