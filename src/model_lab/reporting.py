"""Save results in a fresh directory for each experiment."""

import json
import tempfile
from pathlib import Path


def create_run(root: Path, model_name: str) -> Path:
    root.mkdir(parents=True, exist_ok=True)
    return Path(tempfile.mkdtemp(prefix=f"{model_name}-", dir=root))


def save_metrics(run: Path, metrics: dict) -> None:
    (run / "metrics.json").write_text(json.dumps(metrics, indent=2) + "\n", encoding="utf-8")


def save_learning_curve(run: Path, history: list[dict[str, float]]) -> None:
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    from matplotlib.figure import Figure

    figure = Figure(figsize=(7, 4), layout="constrained")
    FigureCanvasAgg(figure)
    axis = figure.subplots()
    epochs = range(1, len(history) + 1)
    axis.plot(epochs, [row["train_loss"] for row in history], label="Training")
    axis.plot(epochs, [row["validation_loss"] for row in history], label="Validation")
    axis.set(xlabel="Epoch", ylabel="Loss", title="Learning curve")
    axis.legend()
    figure.savefig(run / "learning-curve.png", dpi=150)
