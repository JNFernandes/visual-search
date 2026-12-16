"""All models of this project. Each file is one model."""

from visual_search.models.clip_model import ClipModel, ClipSearchModel
from visual_search.models.fine_tuned_clip import FineTunedClipModel

__all__ = ["ClipModel", "ClipSearchModel", "FineTunedClipModel"]