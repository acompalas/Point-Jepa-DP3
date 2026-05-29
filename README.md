# Point-JEPA + DP3

Integration of a frozen [Point-JEPA](https://github.com/Ayumu-J-S/Point-JEPA) encoder as a drop-in replacement for the DP3 point cloud encoder in [3D Diffusion Policy](https://github.com/YanjieZe/3D-Diffusion-Policy). The Point-JEPA checkpoint is used as-is — no finetuning. Only a new `PointJEPAExtractor` module, a Hydra config `dp3_jepa.yaml`, and Python 3.8 compatibility patches were added to the DP3 codebase.

Evaluated on three Adroit dexterous manipulation tasks (hammer, door, pen) with 10 expert demonstrations each, across three projection dimensionalities (64, 128, 256).

## Data

To get the Adroit demonstration data, follow the same instructions as the [original DP3 repo](https://github.com/YanjieZe/3D-Diffusion-Policy).

## Usage

Generate demonstrations:
```bash
bash scripts/gen_demonstration_adroit.sh hammer
bash scripts/gen_demonstration_adroit.sh door
bash scripts/gen_demonstration_adroit.sh pen
```

Train with Point-JEPA encoder:
```bash
bash scripts/train_policy.sh dp3_jepa adroit_hammer 0112 0 0
bash scripts/train_policy.sh dp3_jepa adroit_door 0112 0 0
bash scripts/train_policy.sh dp3_jepa adroit_pen 0112 0 0
```

Train DP3 baseline:
```bash
bash scripts/train_policy.sh dp3 adroit_hammer 0112 0 0
```

Evaluate:
```bash
bash scripts/eval_policy.sh dp3_jepa adroit_hammer 0112 0 0
```
