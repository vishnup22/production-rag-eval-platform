from __future__ import annotations

from dataclasses import dataclass, field

from src.config import load_thresholds
from src.evaluation.metrics import MetricResult


@dataclass
class GateResult:
    passed: bool
    metrics: list[MetricResult] = field(default_factory=list)
    failures: list[str] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)
    overall_score: float = 0.0

    def to_dict(self) -> dict:
        return {
            "passed": self.passed,
            "overall_score": self.overall_score,
            "failures": self.failures,
            "warnings": self.warnings,
            "metrics": [
                {
                    "name": m.name,
                    "value": m.value,
                    "passed": m.passed,
                    "threshold": m.threshold,
                    "details": m.details,
                }
                for m in self.metrics
            ],
        }


class QualityGate:
    def __init__(self, thresholds: dict | None = None):
        self.config = thresholds or load_thresholds()
        self.gates = self.config.get("gates", {})
        self.regression_tolerance = self.config.get("regression_tolerance", 0.05)

    def evaluate(
        self,
        aggregate_metrics: dict[str, float],
        baseline: dict[str, float] | None = None,
    ) -> GateResult:
        results: list[MetricResult] = []
        failures: list[str] = []
        warnings: list[str] = []
        weighted_score = 0.0
        total_weight = 0.0

        for name, gate_cfg in self.gates.items():
            value = aggregate_metrics.get(name)
            if value is None:
                continue

            weight = gate_cfg.get("weight", 0.1)
            total_weight += weight

            if "min" in gate_cfg:
                threshold = gate_cfg["min"]
                passed = value >= threshold
                details = f"min threshold: {threshold}"
            elif "max" in gate_cfg:
                threshold = gate_cfg["max"]
                passed = value <= threshold
                details = f"max threshold: {threshold}"
            else:
                threshold = None
                passed = True
                details = "no threshold"

            results.append(
                MetricResult(
                    name=name,
                    value=value,
                    passed=passed,
                    threshold=threshold,
                    details=details,
                )
            )

            if passed:
                if "min" in gate_cfg:
                    weighted_score += weight * min(1.0, value / gate_cfg["min"])
                else:
                    weighted_score += weight
            else:
                failures.append(f"{name}={value:.3f} failed ({details})")

            if baseline and name in baseline:
                prev = baseline[name]
                if "min" in gate_cfg:
                    drop = prev - value
                    if drop > self.regression_tolerance:
                        warnings.append(
                            f"{name} regressed by {drop:.3f} (was {prev:.3f})"
                        )
                elif "max" in gate_cfg:
                    rise = value - prev
                    if rise > self.regression_tolerance * gate_cfg["max"]:
                        warnings.append(
                            f"{name} regressed by {rise:.1f} (was {prev:.1f})"
                        )

        overall = weighted_score / total_weight if total_weight else 0.0
        passed = len(failures) == 0

        return GateResult(
            passed=passed,
            metrics=results,
            failures=failures,
            warnings=warnings,
            overall_score=overall,
        )
