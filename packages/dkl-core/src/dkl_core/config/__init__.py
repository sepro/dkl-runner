"""Configuration models (setup.md, Section 4).

Each phase adds its own section model. All models forbid unknown keys,
so a typo in a YAML file fails loudly instead of being ignored.
"""

from dkl_core.config.base import StrictModel, load_yaml

__all__ = ["StrictModel", "load_yaml"]
