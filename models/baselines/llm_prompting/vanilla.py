"""Vanilla prompt for causal relation detection, adapted from the provided baseline."""


def base_question(source: str, target: str) -> str:
    return f"Question: Is there a causal relationship between {source} and {target}?"


def build_prompt(context: str, source: str, target: str) -> str:
    input_eci = f"Text: {context}\n Source: {source}\n Target: {target}\n"
    return input_eci + base_question(source, target)
