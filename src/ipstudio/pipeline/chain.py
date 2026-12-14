"""What a pipeline stage is, and the rule that keeps pictures out of the measurements.

Every result belongs to one of two branches:

* **quantitative**: pixel values keep their physical meaning (reflectance and what is derived
  from it). Only these may be measured;
* **visual**: made to be looked at (stretched, boosted, clipped). Such values look better and mean
  less: an NDVI computed from them would be wrong without looking wrong.

A quantitative stage may never read a visual result. :func:`check_chain` verifies this before
anything runs, and :class:`Workspace` again at every access.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Iterable, Sequence
from dataclasses import dataclass, field
from enum import Enum
from typing import Any, ClassVar, Literal

from ipstudio.pipeline.config import PipelineConfig

__all__ = ["Branch", "BranchError", "Outcome", "Stage", "StageView", "Workspace", "check_chain"]


class Branch(str, Enum):
    """Whether values can be measured or only looked at."""

    QUANTITATIVE = "quantitative"
    VISUAL = "visual"


class BranchError(RuntimeError):
    """A quantitative stage asked for a visual result."""


#: ``done``: the stage's work; ``corrected``; ``not needed``: checked, nothing to correct;
#: ``left alone``: a defect was found but the settings say not to act.
Status = Literal["done", "corrected", "not needed", "left alone"]


@dataclass(frozen=True)
class Outcome:
    """What a stage did: a status, one sentence, and the numbers behind it."""

    status: Status
    summary: str
    numbers: dict[str, Any] = field(default_factory=dict)


class Workspace:
    """Results of a run by name, each with its branch and the stage that made it."""

    def __init__(self) -> None:
        self._items: dict[str, tuple[Any, Branch, str]] = {}

    def put(self, name: str, value: Any, branch: Branch, made_by: str) -> None:
        """Store or replace a result."""
        self._items[name] = (value, branch, made_by)

    def get(self, name: str, reader: Branch = Branch.VISUAL) -> Any:
        """Return a result to a reader of the given branch."""
        if name not in self._items:
            raise KeyError(f"No result named {name!r}; there are {sorted(self._items)}.")
        value, branch, made_by = self._items[name]
        if reader is Branch.QUANTITATIVE and branch is Branch.VISUAL:
            raise BranchError(
                f"{name!r} was made for display by {made_by!r} and cannot be measured."
            )
        return value

    def branch(self, name: str) -> Branch:
        """Return the branch of a result."""
        return self._items[name][1]

    def __contains__(self, name: str) -> bool:
        return name in self._items


class Stage(ABC):
    """One step of the chain: what it reads, what it makes, and the question it answers."""

    key: ClassVar[str]
    title: ClassVar[str]
    question: ClassVar[str]
    branch: ClassVar[Branch] = Branch.QUANTITATIVE
    needs: ClassVar[tuple[str, ...]] = ()
    gives: ClassVar[tuple[str, ...]] = ()

    @abstractmethod
    def run(self, data: StageView, config: PipelineConfig) -> Outcome:
        """Do the work: read from ``data``, store results in it and report."""


class StageView:
    """A stage's window on the workspace: only what it declared, and only its branch's."""

    def __init__(self, workspace: Workspace, stage: Stage) -> None:
        self._workspace, self._stage = workspace, stage

    def __getitem__(self, name: str) -> Any:
        if name not in self._stage.needs:
            raise KeyError(f"Stage {self._stage.key} did not declare that it needs {name!r}.")
        return self._workspace.get(name, self._stage.branch)

    def __setitem__(self, name: str, value: Any) -> None:
        if name not in self._stage.gives:
            raise KeyError(f"Stage {self._stage.key} did not declare that it gives {name!r}.")
        self._workspace.put(name, value, self._stage.branch, self._stage.title)


def check_chain(stages: Sequence[Stage], available: Iterable[str]) -> None:
    """Verify that every stage finds what it needs, from a branch it may read."""
    made: dict[str, Branch] = dict.fromkeys(available, Branch.QUANTITATIVE)
    for stage in stages:
        for name in stage.needs:
            if name not in made:
                raise ValueError(f"Stage {stage.key} needs {name!r}, which nothing makes first.")
            if stage.branch is Branch.QUANTITATIVE and made[name] is Branch.VISUAL:
                raise BranchError(f"Stage {stage.key} measures, but {name!r} is made for display.")
        made.update(dict.fromkeys(stage.gives, stage.branch))
