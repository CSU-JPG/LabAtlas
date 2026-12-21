"""Strict JSON decoding shared by the simulator and public tool clients."""

def reject_constant(_name):
    raise ValueError("Non-finite JSON number")


def unique_pairs(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError("Duplicate JSON key")
        result[key] = value
    return result
