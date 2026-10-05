"""Return consumer output-contract errors through the client's existing repair slot.

Only model-output checks belong here. Data integrity, transport and resource
failures must retain their own meaning instead of asking a model to repair them.
"""


def checked_report(client, messages, *, validate, purpose, **kwargs):
    def response_check(payload):
        try:
            validate(payload)
        except (ValueError, TypeError, KeyError) as error:
            return {"category": "output_contract", "owner": purpose,
                    "exception_type": type(error).__name__, "expected": str(error),
                    "received": "See the preceding assistant response; correct only this contract violation."}
        return None

    checked = getattr(client, "complete_checked", None)
    if callable(checked):
        return checked(messages, purpose=purpose, response_check=response_check, **kwargs)
    return client.complete(messages, purpose=purpose, **kwargs)
