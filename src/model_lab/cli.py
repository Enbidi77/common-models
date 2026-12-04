"""Train lessons, fit classical baselines, or reload a trained model."""

import argparse
from pathlib import Path

import torch
from torch import nn

from model_lab.classical import CLASSICAL_MODELS, fit_baseline
from model_lab.data import DATASETS
from model_lab.models import TORCH_LESSONS
from model_lab.reporting import create_run, save_learning_curve, save_metrics
from model_lab.training import batches, evaluate, train_epoch


def positive_int(value: str) -> int:
    number = int(value)
    if number < 1:
        raise argparse.ArgumentTypeError("Expected an integer greater than zero")
    return number


def random_seed(value: str) -> int:
    number = int(value)
    if not 0 <= number < 2**32:
        raise argparse.ArgumentTypeError("Expected an integer from 0 through 4294967295")
    return number


def add_run_options(command: argparse.ArgumentParser) -> None:
    command.add_argument("--seed", type=random_seed, default=42, help="Dataset and model seed")
    command.add_argument("--output", type=Path, default=Path("runs"), help="Parent directory for runs")


def format_metrics(metrics: dict[str, float]) -> str:
    return "  ".join(f"{name}={value:.4f}" for name, value in metrics.items())


def train(args: argparse.Namespace) -> None:
    lesson = TORCH_LESSONS[args.model]
    epochs = args.epochs if args.epochs is not None else lesson.epochs
    device = torch.device(args.device)
    torch.manual_seed(args.seed)
    dataset = DATASETS[lesson.dataset](args.seed)
    train_batches = batches(dataset.train, args.batch_size, shuffle_seed=args.seed)
    validation_batches = batches(dataset.validation, args.batch_size)
    test_batches = batches(dataset.test, args.batch_size)

    model = lesson.build().to(device)
    loss_fn = nn.MSELoss() if lesson.dataset == "regression" else nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=lesson.learning_rate)
    history = []
    for epoch in range(1, epochs + 1):
        train_loss = train_epoch(model, train_batches, loss_fn, optimizer, device)
        validation = evaluate(model, validation_batches, loss_fn, device)
        history.append({
            "train_loss": train_loss,
            **{f"validation_{name}": value for name, value in validation.items()},
        })
        print(f"Epoch {epoch:2}/{epochs}  train_loss={train_loss:.4f}  validation {format_metrics(validation)}")

    test = evaluate(model, test_batches, loss_fn, device)
    run = create_run(args.output, args.model)
    torch.save({
        "model": args.model,
        "seed": args.seed,
        "state_dict": model.state_dict(),
    }, run / "model.pt")
    save_metrics(run, {
        "model": args.model,
        "dataset": lesson.dataset,
        "seed": args.seed,
        "device": str(device),
        "epochs": epochs,
        "batch_size": args.batch_size,
        "learning_rate": lesson.learning_rate,
        "history": history,
        "test": test,
    })
    save_learning_curve(run, history)
    print(f"Test  {format_metrics(test)}")
    print(f"Results saved to {run}")


def baseline(args: argparse.Namespace) -> None:
    data = DATASETS["digits"](args.seed)
    scores = fit_baseline(args.model, data, args.seed)
    run = create_run(args.output, args.model)
    save_metrics(run, {"model": args.model, "dataset": "digits", "seed": args.seed, **scores})
    for split, metrics in scores.items():
        print(f"{split.title()}  {format_metrics(metrics)}")
    print(f"Results saved to {run}")


def predict(args: argparse.Namespace, parser: argparse.ArgumentParser) -> None:
    if not args.checkpoint.is_file():
        parser.error(f"Checkpoint file does not exist: {args.checkpoint}")
    checkpoint = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
    lesson = TORCH_LESSONS[checkpoint["model"]]
    test = DATASETS[lesson.dataset](checkpoint["seed"]).test
    if not 0 <= args.index < len(test.targets):
        parser.error(f"Test index must be between 0 and {len(test.targets) - 1}")

    model = lesson.build()
    model.load_state_dict(checkpoint["state_dict"])
    model.eval()
    with torch.inference_mode():
        output = model(test.features[args.index].unsqueeze(0))

    target = test.targets[args.index].item()
    if lesson.dataset == "regression":
        print(f"Test example {args.index}  prediction={output.item():.4f}  target={target:.4f}")
    else:
        prediction = output.argmax(dim=1).item()
        print(f"Test example {args.index}  predicted_class={prediction}  target_class={target}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Learn model architectures using small local datasets.")
    commands = parser.add_subparsers(dest="command", required=True)

    train_parser = commands.add_parser("train", help="Train a PyTorch model")
    train_parser.add_argument("model", choices=TORCH_LESSONS)
    train_parser.add_argument("--epochs", type=positive_int, help="Override the lesson's default")
    train_parser.add_argument("--batch-size", type=positive_int, default=64)
    train_parser.add_argument("--device", choices=("cpu", "cuda", "mps"), default="cpu")
    add_run_options(train_parser)

    baseline_parser = commands.add_parser("baseline", help="Fit a scikit-learn model")
    baseline_parser.add_argument("model", choices=CLASSICAL_MODELS)
    add_run_options(baseline_parser)

    predict_parser = commands.add_parser("predict", help="Reload a model and predict a test example")
    predict_parser.add_argument("checkpoint", type=Path)
    predict_parser.add_argument("--index", type=int, default=0, help="Zero-based test example index")

    args = parser.parse_args()
    # A single PyTorch thread avoids thread scheduling overhead on these tiny batches.
    torch.set_num_threads(1)
    if args.command == "train":
        if args.device == "cuda" and not torch.cuda.is_available():
            train_parser.error("CUDA is unavailable in this PyTorch environment")
        if args.device == "mps" and not torch.backends.mps.is_available():
            train_parser.error("MPS is unavailable in this PyTorch environment")
        train(args)
    elif args.command == "baseline":
        baseline(args)
    else:
        predict(args, predict_parser)
