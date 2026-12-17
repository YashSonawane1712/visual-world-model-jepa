# Run commands (Windows PowerShell, VS Code terminal: Ctrl+`)

## A. One-time setup
```powershell
cd visual_world_model_jepa
py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1
# if blocked: Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass ; .\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip setuptools wheel
pip install torch torchvision          # or the CUDA command from https://pytorch.org/get-started/locally/
pip install -r requirements.txt
python -c "import torch, gymnasium, numpy; print(torch.__version__, gymnasium.__version__, torch.cuda.is_available())"
```

## B. Verify (1-2 min)
```powershell
python -m pytest
python scripts/00_smoke_test.py
```

## C. Full study, in order
```powershell
python scripts/01_collect_data.py --config configs/default.yaml
python scripts/02_validate_data.py --config configs/default.yaml
python scripts/03_train.py --config configs/default.yaml
python scripts/04_evaluate.py --checkpoint checkpoints/best_model.pt
python scripts/05_run_ablations.py --config configs/default.yaml --skip-existing
python scripts/06_make_figures.py
```

## D. Useful variants
```powershell
python scripts/03_train.py --config configs/default.yaml --resume                    # resume interrupted training
python scripts/03_train.py --config configs/vit_transformer.yaml                     # variant B alone
python scripts/04_evaluate.py --checkpoint checkpoints/vit_tf/best_model.pt
python scripts/05_run_ablations.py --config configs/default.yaml --seeds 42 43 44 --skip-existing   # 3 seeds
python scripts/05_run_ablations.py --config configs/default.yaml --only default vit_tf               # subset
python scripts/05_run_ablations.py --config configs/default.yaml --include-optional                  # + single_frame, vit_ssm
python scripts/03_train.py --config configs/default.yaml --set train.epochs=5 data.n_episodes=40    # quick trial (collect with same --set first)
```
