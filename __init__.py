# H3 SelfLift DualStage Sampler with integrated VRAM management.
# Self-contained fork of selflift-Avatar: engine copied locally, no import dependency
# on the original plugin. Node names prefixed with H3SelfLiftDualStage to avoid registration collisions.
from .nodes import NODE_CLASS_MAPPINGS, NODE_DISPLAY_NAME_MAPPINGS

WEB_DIRECTORY = "./web"

__all__ = ["NODE_CLASS_MAPPINGS", "NODE_DISPLAY_NAME_MAPPINGS", "WEB_DIRECTORY"]
