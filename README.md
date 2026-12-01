# Adversarial Patch Attacks on Traffic-Sign Perception

> **Work in progress (Nov–Dec 2026).** Results, figures and the technical report will appear here when the experiments finish.

This project asks how small, physical-style adversarial stickers on a Stop sign affect a traffic-sign classifier, and, more importantly, how that misclassification changes **driving behaviour** (speed at the stop line, stop-line overruns) in a simple approach simulator.

Research questions:

1. **Digital vulnerability:** how fast does a strong GTSRB classifier fail under L∞ attacks (FGSM, PGD) as ε grows?
2. **Physical-style patches:** can one universal patch covering 2–15% of the image make Stop signs read as *Speed limit 80*, under rotation, scale, lighting and blur (Expectation over Transformation)?
3. **Transferability:** does a patch optimised on one model fool architectures it never saw?
4. **Defenses, evaluated honestly:** do adversarial training and input preprocessing (JPEG, median filter) still help once the attacker adapts (BPDA)?
5. **Behavioural impact:** how does patch size translate into missed stops, and does temporal smoothing across frames help?

## Setup

```bash
python -m venv .venv && source .venv/bin/activate   # Python 3.11
pip install -r requirements.txt
pip install --no-deps "torchattacks>=3.5"   # cross-check only; its pinned deps conflict
python -m src.data      # downloads GTSRB, caches 64x64 tensors, saves sanity figures
pytest -q
```

GPU experiments run on Google Colab via [`notebooks/colab_runner.ipynb`](notebooks/colab_runner.ipynb), or on Kaggle via [`notebooks/kaggle_runner.ipynb`](notebooks/kaggle_runner.ipynb) (same scripts; inputs from a Kaggle dataset instead of Google Drive).

## Ethics

All experiments run in simulation on the public GTSRB dataset. No patch was printed or placed on a real road sign, and none should be. The aim is to measure risk and evaluate defenses, not to enable attacks on real vehicles.

## Licence

MIT. See [LICENSE](LICENSE).
