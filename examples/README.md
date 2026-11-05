# Cora experiment

Use `cora_experiments.ipynb` at the repository root for the full experiment and plots. It imports the reusable Python modules.

For a command-line run:

```sh
python run_cora.py --device auto
python train_distillation.py --run-dir runs/<embedding-run> --device auto
```

Use `--device cuda` on a GPU runtime or `--device cpu` locally. Outputs are saved under `runs/`.
