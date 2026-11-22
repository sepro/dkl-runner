from __future__ import annotations

from pathlib import Path

import yaml
from pydantic import BaseModel, ConfigDict


class StrictModel(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)


def load_yaml[ModelT: BaseModel](path: Path, model: type[ModelT]) -> ModelT:
    with path.open() as file:
        return model.model_validate(yaml.safe_load(file) or {})
