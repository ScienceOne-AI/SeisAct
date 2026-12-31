"""Offline SeisAct-1.7B native inference."""
from .api import SeisAct
from .seismic_qwen import TASKS
__all__ = ["SeisAct", "TASKS"]
