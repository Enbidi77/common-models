# PyTorch Model Lab

Train eight small models and compare how they learn. The project uses Python 3.12, PyTorch for training, NumPy for synthetic data, scikit-learn for datasets and classical models, and Matplotlib for learning curves. The examples run on a CPU and use data bundled with scikit-learn or generated locally.

## Quick start

Install [uv](https://docs.astral.sh/uv/getting-started/installation/) and run these commands from the project directory. `uv sync` installs Python 3.12 if needed and creates `.venv`.

```sh
uv sync
uv run model-lab train linear
```

The command prints training and validation loss by epoch, test RMSE, and the directory containing the results. The next experiment trains a classifier on handwritten digits.

```sh
uv run model-lab train logistic
uv run model-lab --help
```

The default environment uses CPU builds of PyTorch on Windows and Linux. On macOS it uses the standard PyPI build. `train --device cuda` and `train --device mps` require a compatible PyTorch build and device. See the [PyTorch installation guide](https://pytorch.org/get-started/locally/) and [uv PyTorch guide](https://docs.astral.sh/uv/guides/integration/pytorch/).

## Learning path

| Model | Command after `uv run model-lab` | What to study |
| --- | --- | --- |
| Linear regression | `train linear` | Use a linear layer, mean squared error, and gradients to recover a noisy numeric relationship. |
| Multinomial logistic regression | `train logistic` | Flatten an image, produce one logit per digit, and optimize cross-entropy. |
| Multilayer perceptron | `train mlp` | Add a hidden layer and ReLU to learn nonlinear relationships between pixels. |
| Convolutional neural network | `train cnn` | Use convolution and pooling to learn features from neighboring pixels. |
| Random forest | `baseline random-forest` | Fit an ensemble of decision trees on the same digit examples and compare test accuracy. |
| K-means | `baseline kmeans` | Group digit images by pixel similarity and measure how well the clusters align with digit labels. |
| Gated recurrent unit | `train gru` | Embed token IDs and pass a hidden state through the sequence. |
| Transformer encoder | `train transformer` | Combine token and position embeddings and use self-attention to classify a sequence. |

The digit lessons share the same stratified train, validation, and test splits for a given seed. The inputs are 8×8 grayscale images. K-means sees only pixels during training. Its adjusted Rand index (ARI) measures agreement between the predicted clusters and the held-out labels. An ARI of 1 means the partitions agree exactly, and values around 0 indicate agreement close to chance. [Digits dataset](https://scikit-learn.org/stable/modules/generated/sklearn.datasets.load_digits.html) · [Adjusted Rand index](https://scikit-learn.org/stable/modules/generated/sklearn.metrics.adjusted_rand_score.html)

The GRU and Transformer receive the same sequence data for a given seed. Each sequence contains 12 token IDs and exactly one occurrence each of `0` and `1`. The target class is `1` when `0` appears first and `0` when `1` appears first. Every split contains pairs with the same filler tokens and opposite marker order, so token counts alone cannot predict the label.

## Read the training loop

1. [data.py](src/model_lab/data.py) generates or loads the data and produces three splits. The validation split tracks learning, and the test split measures final performance.
2. [models.py](src/model_lab/models.py) defines each architecture and its default number of epochs and learning rate.
3. [training.py](src/model_lab/training.py) shows how `DataLoader` creates batches and how predictions, loss, gradients, and optimizer updates fit together. Evaluation uses `model.eval()` and `torch.inference_mode()`.
4. [cli.py](src/model_lab/cli.py) assembles the training loop and evaluates the final epoch's model on the test split. [classical.py](src/model_lab/classical.py) implements the scikit-learn comparisons.

For more background on tensors, autograd, and optimization, see [PyTorch Learn the Basics](https://docs.pytorch.org/tutorials/beginner/basics/intro.html).

## Inspect a run

Each run creates its own directory under `runs/`. PyTorch runs save `metrics.json`, `learning-curve.png`, and `model.pt`. Scikit-learn runs save validation and test scores in `metrics.json`.

In PowerShell, reload the most recent CNN checkpoint and predict a held-out digit.

```powershell
uv run model-lab train cnn
$run = Get-ChildItem runs -Directory -Filter 'cnn-*' | Sort-Object LastWriteTime -Descending | Select-Object -First 1
uv run model-lab predict (Join-Path $run.FullName 'model.pt') --index 0
```

On any platform, you can pass the path to `model.pt` from the directory printed by `train`. The checkpoint stores the weights, model name, and dataset seed. The `predict` command reconstructs the model and uses the seed to find the same held-out split. [PyTorch checkpoint tutorial](https://docs.pytorch.org/tutorials/beginner/basics/saveloadrun_tutorial.html)

## Try an experiment

- Run `uv run model-lab train cnn --epochs 5 --seed 42` and then run it with `--epochs 20`. Compare validation loss and use the test metric to describe final performance after deciding how many epochs to train.
- Run logistic regression, the MLP, and the CNN with the same seed. Compare accuracy and use `models.py` to trace what each layer does to the image shape.
- In the Transformer, temporarily omit the positional embeddings in `forward`. Train again and compare validation accuracy. Predict what happens when attention receives token embeddings and the output is averaged over positions.
