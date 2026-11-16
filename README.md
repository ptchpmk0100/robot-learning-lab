# robot-learning-lab

A breadth-first extension of [teleop-il](https://github.com/ptchpmk0100/webcam-teleop-imitation): webcam hand teleop of
a simulated SO-101 arm, demonstrations, and imitation policies that lift a cube (100/100 held-out in simulation).

This repository builds on that finished project, pinned as a git submodule (`vendor/teleop-il`), and extends it one
verified step at a time: stress testing, data generation, policy designs, deployment and more. Work in progress.

```
git clone --recurse-submodules <this repo>
env -u PYTHONPATH uv sync
(cd vendor/teleop-il && ./scripts/fetch_assets.sh)      # robot model, hand model, ONNX Runtime (pinned)
env -u PYTHONPATH uv run pytest
```
