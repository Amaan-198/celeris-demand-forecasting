"""Typed settings loaded from ``configs/default.toml`` with command-line overrides.

    s = load()                                         # defaults
    s = load(overrides=["structural.half_life=10"])    # dotted overrides (values parsed as TOML)
    s.structural_params()                              # -> models.structural.Params
    s.snapshot()                                       # TOML text, saved next to every experiment

Every module receives its section from here, so a new idea is a config change, not a code edit.
"""

from __future__ import annotations

import copy
import tomllib
from dataclasses import dataclass, field
from pathlib import Path

from . import config as C

DEFAULT = C.ROOT / "configs" / "default.toml"


@dataclass
class Settings:
    raw: dict
    source: Path
    overrides: list[str] = field(default_factory=list)

    # ------------------------------------------------------------------ sections
    def section(self, name: str) -> dict:
        return copy.deepcopy(self.raw.get(name, {}))

    @property
    def raw_dir(self) -> Path:
        p = Path(self.raw["paths"]["raw"])
        return p if p.is_absolute() else C.ROOT / p

    @property
    def origins(self) -> list[str]:
        return list(self.raw["backtest"]["origins"])

    @property
    def horizon(self) -> int:
        return int(self.raw["backtest"]["horizon"])

    def tuning_protocol(self) -> tuple[list[str], str]:
        """(origins, truth_end) for experiments: tuning origins, scored only up to the locked origin.
        Raises if the settings would let a tuning fold see the locked origin's future."""
        b = self.raw["backtest"]
        origins, locked = list(b["tune_origins"]), str(b["locked_origin"])
        truth_end = str(b.get("tune_truth_end", locked))
        if locked in origins or truth_end > locked or any(o >= truth_end for o in origins):
            raise ValueError(f"tuning protocol leaks into the locked origin {locked}: {origins}, truth_end {truth_end}")
        return origins, truth_end

    def structural_params(self):
        from .models.structural import Params

        return Params(**self.section("structural"))

    def driver_config(self):
        from .features.drivers import DriverConfig

        d = self.section("drivers")
        d["exclude_years"] = tuple(d.get("exclude_years", ()))
        return DriverConfig(**d)

    # ------------------------------------------------------------------ export
    def snapshot(self) -> str:
        return dumps(self.raw)


def _parse_value(text: str):
    try:
        return tomllib.loads(f"v = {text}")["v"]
    except tomllib.TOMLDecodeError:
        return text  # bare strings: --set forecast.model=structural


def apply_override(raw: dict, item: str) -> None:
    key, _, value = item.partition("=")
    *parents, leaf = key.strip().split(".")
    node = raw
    for p in parents:
        node = node.setdefault(p, {})
    if leaf not in node and parents and parents[0] in raw:
        known = ", ".join(sorted(node))
        raise KeyError(f"unknown setting '{key}'. Known keys in [{'.'.join(parents)}]: {known}")
    node[leaf] = _parse_value(value.strip())


def load(path: str | Path | None = None, overrides: list[str] | None = None) -> Settings:
    path = Path(path) if path else DEFAULT
    raw = tomllib.loads(path.read_text(encoding="utf-8"))
    for o in overrides or []:
        apply_override(raw, o)
    return Settings(raw=raw, source=path, overrides=list(overrides or []))


def dumps(d: dict, prefix: str = "") -> str:
    """Minimal TOML writer for the settings structure (tables, scalars, lists)."""

    def fmt(v):
        if isinstance(v, bool):
            return "true" if v else "false"
        if isinstance(v, str):
            return '"' + v.replace("\\", "\\\\").replace('"', '\\"') + '"'
        if isinstance(v, (list, tuple)):
            return "[" + ", ".join(fmt(x) for x in v) + "]"
        return repr(v)

    scalars = {k: v for k, v in d.items() if not isinstance(v, dict)}
    tables = {k: v for k, v in d.items() if isinstance(v, dict)}
    out = [f"{k} = {fmt(v)}" for k, v in scalars.items()]
    for k, v in tables.items():
        name = f"{prefix}.{k}" if prefix else k
        out.append(f"\n[{name}]")
        out.append(dumps(v, name))
    return "\n".join(x for x in out if x != "")
