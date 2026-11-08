"""Interface every demo model wrapper must follow (docs/contracts.md, section 8).

Each model lives in demo/models/<model_id>.py and defines:

    MODEL_ID = "ilif"          # one of the fixed model IDs (common/pred_io.MODEL_IDS)
    SUPPORTS_LIVE = False      # True only if the model can run on a new document inside the demo

    def predict(doc, mode="precomputed"):
        ...

Modes:
- "precomputed": read predictions straight from predictions/<model_id>/ (no model is loaded).
- "live": run the model on `doc`. Dr.ECI through the API; DiffusECI / RoBERTa only when a GPU is available;
  iLIF does not support live mode (environment conflict).

This file only documents the interface; it is not meant to be called.
"""
from typing import Any, Dict, List

MODEL_ID = None  # type: str
SUPPORTS_LIVE = False


def predict(doc, mode="precomputed"):
    # type: (Dict[str, Any], str) -> List[Dict[str, Any]]
    """Predict causal relations for every candidate event pair of one document.

    Args:
        doc: one line of data/manifest/documents.jsonl:
             {doc_id, topic, sentences: [[token, ...], ...],
              events: [{event_id, sent_id, token_start, token_end, trigger}]}
        mode: "precomputed" or "live" (live only if SUPPORTS_LIVE is True).

    Returns:
        A list with one dict per event pair (e1 before e2 in the text):
            {"e1": str, "e2": str, "pair_type": "intra" | "inter",
             "score": float | None,     # probability of the causal class; None if the model has none
             "pred": 0 | 1,
             "explanation": str | None} # e.g. Dr.ECI reasoning; None if not available

    Raises:
        ValueError: unknown mode, or mode="live" when SUPPORTS_LIVE is False.
    """
    raise NotImplementedError("demo/interface.py only documents the interface; implement demo/models/<model_id>.py")
