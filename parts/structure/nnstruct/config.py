"""Where the corpus-dependent models live.

NNSTRUCT_MODELS selects the model set: unset = nnstruct/models (EWT+GUM, CC BY-NC-SA because of
GUM), "ewt" = nnstruct/models/ewt (EWT only, CC BY-SA 4.0), or any absolute path.
NNSTRUCT_CORPUS (training scripts) = "both" or "ewt"."""
import os

HERE = os.path.dirname(os.path.abspath(__file__))
SHARED = os.path.join(HERE, "models")


def models_dir():
    m = os.environ.get("NNSTRUCT_MODELS", "")
    if not m:
        return SHARED
    return m if os.path.isabs(m) else os.path.join(SHARED, m)


def corpus():
    return os.environ.get("NNSTRUCT_CORPUS", "both")
