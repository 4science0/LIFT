# LIFT: Anonymous Review Code

This package contains the core implementation of LIFT for molecular flow-matching post-training. It includes the positive imitation branch, reference-guided negative branch, anchor regularization, reward partitioning, and history-aware scaffold selection used by LIFT-Div.

## Expected assets

Place the pretrained backbone checkpoint at:

```text
prior.ckpt
```

Place the preprocessed molecular splits at:

```text
../datasets/train.smol
../datasets/val.smol
../datasets/test.smol
```

These assets follow the data representation of the underlying molecular flow-matching backbone and are not duplicated in this review package.

## Example

```bash
bash scripts/run_lift.sh
```

The default example runs QED+SA post-training. Task selection and the principal LIFT settings are exposed in `train_lift.py`; the method implementation is in `lift_core/models/lift.py`.

## Main dependencies

Python 3.10+, PyTorch, Lightning, RDKit, Open Babel, NumPy, SciPy, pandas, torchmetrics, and tqdm. Optional reward backends are only required for the corresponding objectives.
