"""Welcome-screen starter chips: the Grievance Builder and common questions."""

from __future__ import annotations

import logging
from dataclasses import dataclass

import chainlit as cl

from core.config import EXAMPLES

logger = logging.getLogger(__name__)


@dataclass(frozen=True, slots=True)
class StarterSpec:
    label: str
    message: str
    informational: bool = False
    assistant_reply: str | None = None
    starts_wizard: bool = False


GRIEVANCE_BUILDER_MESSAGE = "Grievance Builder"
GRIEVANCE_BUILDER_GUIDE = (
    "You selected **Grievance Builder**—a 6-step guided intake with a review screen:\n"
    "1. What happened *(required)*\n"
    "2. Key dates *(required — checks Step 1 / Step 2 timelines)*\n"
    "3. Contract articles *(optional — suggests candidate articles if skipped)*\n"
    "4. Management response *(optional)*\n"
    "5. Witnesses & evidence *(optional)*\n"
    "6. Remedy sought *(required)*\n\n"
    "**What you'll need:** incident summary, date of incident/notification, any known articles, "
    "management response and evidence if available, and desired remedy.\n\n"
    "**Important:** Any generated analysis and editable PDFs are **drafts for human steward and "
    "Staff Representative review only**—they are not ready to file."
)

STARTER_SPECS: tuple[StarterSpec, ...] = (
    StarterSpec(
        label="Discipline Just Cause",
        message=EXAMPLES[0],
    ),
    StarterSpec(
        label="Steward Rights",
        message=EXAMPLES[1],
    ),
    StarterSpec(
        label="Grievance Builder",
        message=GRIEVANCE_BUILDER_MESSAGE,
        informational=True,
        assistant_reply=GRIEVANCE_BUILDER_GUIDE,
        starts_wizard=True,
    ),
)

for _spec in STARTER_SPECS:
    if _spec.informational and not (_spec.assistant_reply or "").strip():
        raise ValueError(f"Informational starter '{_spec.label}' requires assistant_reply")
    if _spec.starts_wizard and not _spec.informational:
        raise ValueError(
            f"Starter '{_spec.label}' starts a wizard but is not informational"
        )

STARTER_BY_MESSAGE: dict[str, StarterSpec] = {spec.message: spec for spec in STARTER_SPECS}


def chainlit_starters() -> list[cl.Starter]:
    return [cl.Starter(label=spec.label, message=spec.message) for spec in STARTER_SPECS]


def resolve_starter(message: str) -> StarterSpec | None:
    """Return the starter whose message this is, or None for a typed question."""
    return STARTER_BY_MESSAGE.get(message)
