"""Editable Tier 2 configuration and lineage state for pertinax RSI."""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import sys
from typing import Any

_MRP_RSI_ROOT = Path(os.environ.get("MRP_RSI_ROOT", "").strip() or (Path.home() / ".local" / "lib" / "mrp-rsi"))
if _MRP_RSI_ROOT.is_dir() and str(_MRP_RSI_ROOT) not in sys.path:
    sys.path.insert(0, str(_MRP_RSI_ROOT))

from mrp_rsi.calibration import CALIBRATION_REPLAY_MIN  # noqa: E402
from mrp_rsi.holdout_ledger import validate_max_holdout_candidates  # noqa: E402
from mrp_rsi.locks_and_io import atomic_write_json, backup_corrupt_file, utc_now_iso  # noqa: E402
from mrp_rsi.schema import load_rsi_manifest  # noqa: E402
from mrp_rsi.stats import validate_finite_float  # noqa: E402

HOLDOUT_LEDGER_SCHEMA = "pertinax-holdout-ledger/v1"
LINEAGE_STATE_SCHEMA = "pertinax-lineage-state/v1"
PINNED_BACKEND = "rocm-triton-flash"

GEN0_ANCHOR_BUNDLE_ID = "ettin400m-set-v6b-full-s42"
GEN0_ANCHOR_THRESHOLDS: dict[str, float] = {
    "tau_abs": 0.62,
    "tau_margin": 0.55,
    "tau_none": 0.20,
}
GEN0_ANCHOR_METRICS: dict[str, float] = {
    "top1": 0.9536461277557943,
    "auto_accept_rate": 0.7940283400809717,
    "confirm_recall": 1.0,
    "inv_wrong_accept_rate": 1.0 - 0.012109623964308477,
    "clopper_pearson_upper_95": 0.018846334304093645,
}
UNTUNED_DEFAULT_THRESHOLDS: dict[str, float] = {
    "tau_abs": 0.80,
    "tau_margin": 0.35,
    "tau_none": 0.20,
}
THRESHOLD_KEYS: tuple[str, ...] = ("tau_abs", "tau_margin", "tau_none")

DEFAULT_MAX_BIAS_DRIFT = 0.25
DEFAULT_MAX_WRONG_UPPER_95 = 0.02
DEFAULT_MIN_POSITIVES = 10
DEFAULT_RETRAIN_MIN_NEW_ROWS = 100
def _xdg_state_dir() -> Path:
    raw = os.environ.get("XDG_STATE_HOME", "").strip()
    return Path(raw) if raw else (Path.home() / ".local" / "state")


def _xdg_data_dir() -> Path:
    raw = os.environ.get("XDG_DATA_HOME", "").strip()
    return Path(raw) if raw else (Path.home() / ".local" / "share")


def _env_path(key: str, fallback: Path) -> Path:
    raw = os.environ.get(key, "").strip()
    return Path(raw) if raw else fallback


DEFAULT_TRAIN_DIR = _env_path("PERTINAX_TRAIN_DIR", _xdg_data_dir() / "pertinax" / "train")
DEFAULT_EVAL_DIR = _env_path("PERTINAX_EVAL_DIR", DEFAULT_TRAIN_DIR / "runs-v6" / "eval-wave2-sealed")
DEFAULT_HOLD_OUT_JSONL = DEFAULT_EVAL_DIR / "eval_v6_ettin400m-set-v6b-full-s42_certify_v2_clean.jsonl"
ANCHOR_SUITE_FILES: dict[str, Path] = {
    "certify_v2_clean": DEFAULT_HOLD_OUT_JSONL,
    "mind2web_test_website": DEFAULT_EVAL_DIR / "eval_v6_ettin400m-set-v6b-full-s42_mind2web_test_website.jsonl",
    "webchain_test": DEFAULT_EVAL_DIR / "eval_v6_ettin400m-set-v6b-full-s42_webchain_test.jsonl",
    "ubuntu_atspi_test": DEFAULT_EVAL_DIR / "eval_v6_ettin400m-set-v6b-full-s42_ubuntu_atspi_test.jsonl",
}
GEN0_SUITE_ANCHOR_METRICS: dict[str, dict[str, float]] = {
    "certify_v2_clean": dict(GEN0_ANCHOR_METRICS),
    "mind2web_test_website": {
        "top1": 0.6910699919549477,
        "auto_accept_rate": 0.42719227674979887,
        "confirm_recall": 1.0,
        "inv_wrong_accept_rate": 1.0 - 0.09416195856873823,
        "clopper_pearson_upper_95": 0.12225525237394863,
    },
    "webchain_test": {
        "top1": 0.5812069663831511,
        "auto_accept_rate": 0.2559740785743216,
        "confirm_recall": 1.0,
        "inv_wrong_accept_rate": 1.0 - 0.13765822784810128,
        "clopper_pearson_upper_95": 0.1670053789859146,
    },
    "ubuntu_atspi_test": {
        "top1": 0.719626168224299,
        "auto_accept_rate": 0.5514018691588785,
        "confirm_recall": 1.0,
        "inv_wrong_accept_rate": 1.0 - 0.1016949152542373,
        "clopper_pearson_upper_95": 0.20831954917550263,
    },
}
DEFAULT_NORM_DIR = _env_path("PERTINAX_NORM_DIR", DEFAULT_TRAIN_DIR / "normalized")


def _default_repo_root() -> Path:
    return Path(__file__).resolve().parent.parent


def _default_pertinax_bin() -> Path:
    raw = os.environ.get("PERTINAX_BIN", "").strip()
    return Path(raw) if raw else (Path.home() / ".local" / "bin" / "pertinax")


@dataclass
class PertinaxRsiConfig:
    repo_root: Path = field(default_factory=_default_repo_root)
    pertinax_bin: Path = field(default_factory=_default_pertinax_bin)
    ledger_dir: Path = field(default_factory=lambda: _env_path("PERTINAX_LEDGER_DIR", _xdg_state_dir() / "pertinax" / "ledger"))
    bundle_dir: Path = field(default_factory=lambda: _env_path("PERTINAX_BUNDLE_DIR", _xdg_state_dir() / "pertinax" / "bundles"))
    runs_root: Path = field(default_factory=lambda: _env_path("PERTINAX_RSI_RUNS_DIR", _xdg_state_dir() / "pertinax" / "rsi-runs"))
    norm_dir: Path = field(default_factory=lambda: DEFAULT_NORM_DIR)
    holdout_eval_jsonl: Path = field(default_factory=lambda: DEFAULT_HOLD_OUT_JSONL)
    fit_replay_jsonl: Path = field(
        default_factory=lambda: DEFAULT_NORM_DIR / "mind2web_atomic_bal_fit_v2_clean.jsonl"
    )
    select_replay_jsonl: Path = field(
        default_factory=lambda: DEFAULT_NORM_DIR / "mind2web_atomic_bal_select_v2_clean.jsonl"
    )
    eval_backend: str = PINNED_BACKEND
    hip_visible_devices: str = field(default_factory=lambda: os.environ.get("HIP_VISIBLE_DEVICES", "0"))
    max_holdout_candidates: int = 2
    min_positives: int = DEFAULT_MIN_POSITIVES
    calibration_replay_min: int = CALIBRATION_REPLAY_MIN
    retrain_min_new_rows: int = DEFAULT_RETRAIN_MIN_NEW_ROWS
    max_bias_drift: float = DEFAULT_MAX_BIAS_DRIFT
    max_wrong_upper_95: float = DEFAULT_MAX_WRONG_UPPER_95
    gen0_anchor_bundle_id: str = GEN0_ANCHOR_BUNDLE_ID
    gen0_anchor_thresholds: dict[str, float] = field(default_factory=lambda: dict(GEN0_ANCHOR_THRESHOLDS))
    gen0_anchor_metrics: dict[str, float] = field(default_factory=lambda: dict(GEN0_ANCHOR_METRICS))
    anchor_suite_files: dict[str, Path] = field(default_factory=lambda: dict(ANCHOR_SUITE_FILES))
    gen0_suite_anchor_metrics: dict[str, dict[str, float]] = field(
        default_factory=lambda: {k: dict(v) for k, v in GEN0_SUITE_ANCHOR_METRICS.items()}
    )

    def __post_init__(self) -> None:
        self.repo_root = Path(self.repo_root)
        self.pertinax_bin = Path(self.pertinax_bin)
        self.ledger_dir = Path(self.ledger_dir)
        self.bundle_dir = Path(self.bundle_dir)
        self.runs_root = Path(self.runs_root)
        self.norm_dir = Path(self.norm_dir)
        self.holdout_eval_jsonl = Path(self.holdout_eval_jsonl)
        self.anchor_suite_files = {str(k): Path(v) for k, v in self.anchor_suite_files.items()}
        self.fit_replay_jsonl = Path(self.fit_replay_jsonl)
        self.select_replay_jsonl = Path(self.select_replay_jsonl)
        self.max_holdout_candidates = validate_max_holdout_candidates(
            self.max_holdout_candidates, max_ceiling=2
        )
        self.max_bias_drift = validate_finite_float(self.max_bias_drift, "max_bias_drift", lo=0.0, hi=1.0)
        self.max_wrong_upper_95 = validate_finite_float(
            self.max_wrong_upper_95, "max_wrong_upper_95", lo=0.0, hi=0.5, strict=True
        )
        if isinstance(self.min_positives, bool) or not isinstance(self.min_positives, int) or self.min_positives < 1:
            raise ValueError(f"min_positives must be int >= 1, got {self.min_positives!r}")
        if (
            isinstance(self.calibration_replay_min, bool)
            or not isinstance(self.calibration_replay_min, int)
            or self.calibration_replay_min < CALIBRATION_REPLAY_MIN
        ):
            raise ValueError(
                f"calibration_replay_min must be int >= {CALIBRATION_REPLAY_MIN}, got {self.calibration_replay_min!r}"
            )
        if (
            isinstance(self.retrain_min_new_rows, bool)
            or not isinstance(self.retrain_min_new_rows, int)
            or self.retrain_min_new_rows < 1
        ):
            raise ValueError(f"retrain_min_new_rows must be int >= 1, got {self.retrain_min_new_rows!r}")

    @property
    def lock_path(self) -> Path:
        return self.runs_root / ".rsi_cycle.lock"

    @property
    def holdout_ledger_path(self) -> Path:
        return self.runs_root / "holdout_ledger.json"

    @property
    def sim_memory_path(self) -> Path:
        return self.runs_root / "sim_memory.json"

    @property
    def lineage_state_path(self) -> Path:
        return self.runs_root / "lineage_state.json"

    @property
    def accumulated_real_path(self) -> Path:
        return self.runs_root / "accumulated_real_train.jsonl"

    @property
    def freeze_path(self) -> Path:
        return self.bundle_dir / "promotions_frozen"


def load_pertinax_rsi_manifest(repo_root: Path) -> dict[str, Any]:
    manifest, errors = load_rsi_manifest(repo_root)
    if manifest is None or errors:
        raise ValueError(f"invalid rsi.json in {repo_root}: {'; '.join(errors)}")
    return manifest


def build_pinned_env(cfg: PertinaxRsiConfig) -> dict[str, str]:
    env = dict(os.environ)
    env["PERTINAX_BUNDLE_DIR"] = str(cfg.bundle_dir)
    env["PERTINAX_LEDGER_DIR"] = str(cfg.ledger_dir)
    env["HIP_VISIBLE_DEVICES"] = str(cfg.hip_visible_devices)
    env["PERTINAX_EVAL_BACKEND"] = str(cfg.eval_backend)
    return env


def default_cycle_id() -> str:
    return "cycle-" + datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")


def load_lineage_state(path: Path) -> dict[str, Any]:
    empty: dict[str, Any] = {
        "schema": LINEAGE_STATE_SCHEMA,
        "gen0_anchor_bundle_id": GEN0_ANCHOR_BUNDLE_ID,
        "active_bundle_id": GEN0_ANCHOR_BUNDLE_ID,
        "history": [],
        "updated_at_utc": utc_now_iso(),
    }
    if not path.is_file():
        return empty
    try:
        raw = json.loads(path.read_text(encoding="utf-8"))
        if not isinstance(raw, dict) or not isinstance(raw.get("history"), list):
            raise ValueError("invalid lineage state structure")
        return raw
    except (OSError, ValueError):
        backup_corrupt_file(path)
        return empty


def save_lineage_state(path: Path, state: dict[str, Any]) -> None:
    payload = dict(state)
    payload["schema"] = LINEAGE_STATE_SCHEMA
    payload["updated_at_utc"] = utc_now_iso()
    atomic_write_json(path, payload)
