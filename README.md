![Bloodgrad — scalar autodiff in Blood](assets/bloodgrad.svg)

**A small [micrograd](https://github.com/karpathy/micrograd)-inspired autodiff engine and neural network library in [Blood](https://blood-lang.org/).**

[Run the demo](#run-the-demo) · [Read the code](#read-the-code) · [Run the tests](#run-the-tests)

## Run the demo

Install Blood **0.0.25** and Clang **16 or newer**. See [Blood's platform prerequisites](https://github.com/anomalyco/blood/tree/v0.0.25#get-started) for details.

```sh
curl -fsSL https://blood-lang.org/install.sh -o /tmp/blood-install.sh
sh /tmp/blood-install.sh --version 0.0.25
export PATH="$HOME/.blood/bin:$PATH"

git clone https://github.com/KhizarImran/bloodgrad.git
cd bloodgrad
blood run
```

The demo trains a `2 → 8 → 1` network on XOR. The target is `+1` when the inputs differ and `-1` when they match. After training, the demo prints all four predictions and reports the time spent training and making predictions in milliseconds. The timings don't include compilation.

![XOR training loss falls from 1.91 to 2.47e-9 over 400 steps](assets/xor-training.svg)

Each dot is a loss printed by `blood run`. The vertical scale is logarithmic so the late improvements stay visible. The fixed seed makes the run repeatable.

### Two moons

```sh
blood run bloodgrad.moons.main
```

The network learns to separate two interlocking crescents. Each dot is a training example; the shaded regions show which class the network predicts at each position. The line between the regions is its decision boundary.

![Animated decision boundary as Bloodgrad learns to separate two interlocking moons](assets/two-moons.gif)

The GIF uses actual model predictions every 25 steps. To regenerate it with [uv](https://docs.astral.sh/uv/):

```sh
blood run bloodgrad.moons.main -- --frames |
  uv run --no-project --with pillow python tools/render_moons.py
```

## Read the code

| File | What it does |
| --- | --- |
| [`engine.blood`](engine.blood) | Records scalar operations on a tape and walks it backward to compute gradients. |
| [`nn.blood`](nn.blood) | Builds neurons, layers, and a multilayer perceptron from those operations. |
| [`demo.blood`](demo.blood) | Runs a full training loop: predict, measure the error, backpropagate, update the weights. |
| [`moons.blood`](moons.blood) | Trains on the two moons and exports decision-boundary snapshots. |
| [`test/`](test/) | Checks individual derivatives, shared paths, and a network learning step. |

Karpathy's Python `Value` objects link directly to their operands. In Bloodgrad, a `Value` is an index into a `Tape`. Each result is recorded after its inputs, so walking the tape backward puts the operations in the right order for backpropagation.

## Run the tests

```sh
blood test --engine vm
```

The VM runs the tests without Clang. Native builds of the demo need Clang.

Inspired by [Andrej Karpathy's micrograd](https://github.com/karpathy/micrograd).
