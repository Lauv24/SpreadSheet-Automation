"""Assign each item name to a spend category: keyword rules, optionally refined by an LLM."""

from __future__ import annotations

import json
import re
from collections.abc import Iterable

from sheetauto.llm import LLM, LLMError

OTHER = "Other"
CATEGORIES = [
    "Lumber & Framing",
    "Drywall & Insulation",
    "Concrete & Masonry",
    "Plumbing",
    "Electrical",
    "HVAC & Ventilation",
    "Cabinets & Countertops",
    "Flooring",
    "Roofing & Siding",
    "Windows & Doors",
    "Paint & Finishing",
    "Hardware & Fasteners",
    OTHER,
]

# Checked in order; the first category with a matching keyword wins.
_RULES: list[tuple[str, list[str]]] = [
    ("Electrical", ["electrical", "ele ", "elec", "wire", "wiring", "breaker", "junction", "conduit", "switch",
                    "socket", "outlet", "gauge", "awg", "mcb", "cable", "led", "light", "lamp", "fixture"]),
    ("Plumbing", ["pvc", "cpvc", "pipe", "plumbing", "faucet", "tap", "shower", "sink", "toilet", "water heater",
                  "geyser", "valve", "drain", "trap", "fitting", "elbow", "tee", "basin", "commode"]),
    ("HVAC & Ventilation", ["hvac", "ventilation", "vent", "duct", "exhaust", "fan", "air con", "ac unit",
                            "thermostat", "furnace", "register"]),
    ("Concrete & Masonry", ["concrete", "cement", "ready mix", "readymix", "mortar", "block", "brick", "rebar",
                            "aggregate", "sand", "grout", "masonry", "tmt", "rmc"]),
    ("Drywall & Insulation", ["drywall", "gypsum", "plaster", "insulat", "sheetrock", "joint compound",
                              "wallboard", "pop", "putty"]),
    ("Paint & Finishing", ["paint", "primer", "caulk", "calk", "sealant", "stain", "varnish", "enamel",
                           "emulsion", "silicone", "base board", "baseboard", "trim", "moulding", "molding"]),
    ("Lumber & Framing", ["lumber", "2x4", "2x6", "4x4", "2x10", "plywood", "osb", "stud", "joist", "beam",
                          "timber", "wood", "framing", "board", "batten", "mdf"]),
    ("Cabinets & Countertops", ["cabinet", "cabinetry", "countertop", "counter top", "vanity", "granite",
                                "quartz", "worktop", "pantry"]),
    ("Flooring", ["floor", "flooring", "carpet", "tile", "vinyl plank", "laminate", "hardwood", "underlay",
                  "skirting", "marble"]),
    ("Roofing & Siding", ["roof", "shingle", "tar paper", "felt", "siding", "gutter", "flashing", "soffit",
                          "fascia", "membrane", "waterproof"]),
    ("Windows & Doors", ["window", "door", "glass", "glazing", "frame", "hinge", "skylight", "shutter"]),
    ("Hardware & Fasteners", ["screw", "nail", "bolt", "nut", "washer", "anchor", "fastener", "bracket",
                              "hardware", "adhesive", "glue", "tape"]),
]


def _padded(name: str) -> str:
    return " " + re.sub(r"[^a-z0-9/.]+", " ", str(name).lower()).strip() + " "


def rule_category(name: str) -> str:
    text = _padded(name)
    for category, keywords in _RULES:
        for kw in keywords:
            if (" " + kw.strip() + " ") in text or (len(kw.strip()) > 4 and kw.strip() in text):
                return category
    return OTHER


_SYSTEM = (
    "You categorise construction and facilities purchase line items for a spend report. "
    "Names may be abbreviated, misspelt or use Indian or US trade terms. Pick exactly one category "
    "per item from the allowed list. Use 'Other' only when nothing fits."
)


class Categorizer:
    """Categorise unique item names. With an LLM, rules are the fallback for anything it misses."""

    def __init__(self, llm: LLM | None = None, batch_size: int = 40):
        self.llm = llm
        self.batch_size = batch_size
        self.cache: dict[str, tuple[str, str]] = {}
        self.errors: list[str] = []

    def categorize(self, names: Iterable[str]) -> dict[str, tuple[str, str]]:
        """Return {name: (category, source)} where source is "llm" or "rules"."""
        unique = [n for n in dict.fromkeys(str(n) for n in names if n is not None and str(n).strip())]
        todo = [n for n in unique if n not in self.cache]
        if self.llm is not None:
            for i in range(0, len(todo), self.batch_size):
                self._llm_batch(todo[i : i + self.batch_size])
        for n in todo:
            self.cache.setdefault(n, (rule_category(n), "rules"))
        return {n: self.cache[n] for n in unique}

    def _llm_batch(self, batch: list[str]) -> None:
        schema = {
            "type": "object",
            "properties": {
                "items": {
                    "type": "array",
                    "items": {
                        "type": "object",
                        "properties": {"id": {"type": "integer"}, "category": {"type": "string", "enum": CATEGORIES}},
                        "required": ["id", "category"],
                        "additionalProperties": False,
                    },
                }
            },
            "required": ["items"],
            "additionalProperties": False,
        }
        payload = json.dumps([{"id": i, "name": n} for i, n in enumerate(batch)], ensure_ascii=False)
        user = f"Allowed categories: {json.dumps(CATEGORIES)}\n\nItems:\n{payload}"
        try:
            data = self.llm.complete_json(_SYSTEM, user, schema)  # type: ignore[union-attr]
        except LLMError as exc:
            self.errors.append(str(exc))
            return
        except Exception as exc:  # network or provider errors: fall back to rules, keep going
            self.errors.append(f"{type(exc).__name__}: {exc}")
            return
        for row in data.get("items", []):
            try:
                idx, cat = int(row["id"]), str(row["category"])
            except (KeyError, TypeError, ValueError):
                continue
            if 0 <= idx < len(batch) and cat in CATEGORIES:
                self.cache[batch[idx]] = (cat, "llm")
