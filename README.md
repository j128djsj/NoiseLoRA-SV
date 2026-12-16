<div align="center">
  <img src="assets/noiselora-hero.svg" width="100%" alt="NoiseLoRA-SV — hierarchical noise-conditioned adaptation for robust speaker verification">
</div>

<div align="center">
  <br>
  <a href="https://www.isca-archive.org/interspeech_2026/gao26_interspeech.html"><img src="https://img.shields.io/badge/INTERSPEECH_2026-ORAL-6d28d9?style=for-the-badge" alt="Interspeech 2026 Oral"></a>
  <a href="https://www.isca-archive.org/interspeech_2026/gao26_interspeech.pdf"><img src="https://img.shields.io/badge/PAPER-PDF-334155?style=for-the-badge" alt="Paper PDF"></a>
  <a href="https://doi.org/10.21437/Interspeech.2026-64"><img src="https://img.shields.io/badge/DOI-10.21437%2FInterspeech.2026--64-0891B2?style=for-the-badge" alt="DOI"></a>
  <a href="LICENSE"><img src="https://img.shields.io/badge/LICENSE-MIT-0ea5e9?style=for-the-badge" alt="MIT License"></a>
</div>

<h1 align="center">NoiseLoRA-SV</h1>

<p align="center">
  <strong>Hierarchical Noise-Conditioned Adaptation with Embedding Distillation for Robust Speaker Verification</strong>
</p>

<p align="center">
  Dai Gao<sup>*</sup> · Chen Jiang<sup>*</sup> · Sizhe Liu · Peng Zhang<br>
  <sub><sup>*</sup> Equal contribution</sub>
</p>

NoiseLoRA-SV is a dynamic, instance-adaptive framework for speaker verification in non-stationary noise. It reconstructs noise explicitly, extracts global and local noise representations, generates LoRA weights on the fly, and aligns noisy speaker embeddings with a frozen clean teacher.

## Why NoiseLoRA-SV

- **Instance-adaptive LoRA** — adaptation weights are generated from the current utterance instead of remaining fixed after training.
- **Hierarchical conditioning** — global noise context guides shallow layers; local time-varying features gate deeper layers frame by frame.
- **Explicit noise modeling** — a CRN reconstructs the additive noise and supplies multi-scale representations through MS-NRH and MAGF.
- **Clean-manifold distillation** — supervised masked InfoNCE pulls noisy embeddings toward clean teacher embeddings without collapsing speaker identity.
- **Cross-backbone design** — the paper validates the method with ECAPA-TDNN, HuBERT Base, and WavLM Base+.

## Architecture

<p align="center">
  <img src="assets/paper/architecture-overview.svg" width="100%" alt="NoiseLoRA-SV architecture from the paper">
</p>

The noisy utterance is processed by two coupled branches. A CRN reconstructs the noise and produces hierarchical noise features, while an ECAPA-TDNN speaker encoder receives dynamic Global and Hierarchical Noise-Conditioned LoRA updates. The frozen clean teacher and reconstruction decoder are used for training supervision; the adapted speaker branch produces the verification embedding.

### Noise-aware adaptation modules

<p align="center">
  <img src="assets/paper/module-details.svg" width="820" alt="MS-NRH, MAGF, and HNC module details from the paper">
</p>

- **MS-NRH + MAGF:** aligns and fuses encoder features from E2, E3, and E4 into local noise features while E4 also yields a global noise embedding.
- **Global Noise-Conditioned LoRA:** generates utterance-specific low-rank projections for the C and S1 stages.
- **Hierarchical Noise-Conditioned LoRA:** combines global hypernetwork weights with a local sigmoid gate at S2 and S3 for frame-level modulation.

<details>
<summary><strong>View the exact architecture configuration from the paper</strong></summary>
<br>
<p align="center">
  <img src="assets/paper/architecture-table.svg" width="760" alt="Exact NoiseLoRA-SV architecture table from the paper">
</p>
</details>

## Results

All values below are reported in the paper. The displayed figures are faithful crops of the original manuscript tables; the numerical content has not been redrawn or modified.

### Seen-noise robustness

<p align="center">
  <img src="assets/paper/seen-noise-results.svg" width="100%" alt="Original paper table for seen-noise results and ablations">
</p>

NoiseLoRA-SV obtains the best average EER in the paper's seen-noise evaluation while retaining a 1.70% clean EER. The ablations isolate the contribution of distillation, explicit noise reconstruction, hierarchical placement, and dynamic conditioning.

### Unseen-noise generalization and noise modeling

<p align="center">
  <img src="assets/paper/unseen-noise-results.svg" width="760" alt="Original paper Tables 3 and 4 for unseen-noise generalization and explicit noise modeling">
</p>

Table 3 reports out-of-domain generalization on NonSpeech100: NoiseLoRA-SV reaches **3.61% average EER** and gives the best result at every tested SNR from 0 to 20 dB. Table 4 shows that explicit noise reconstruction outperforms noise-attribute estimation on both seen and unseen conditions.

### Cross-backbone applicability

<p align="center">
  <img src="assets/paper/cross-backbone-results.svg" width="760" alt="Original paper table for cross-backbone applicability">
</p>

The same adaptation idea improves ECAPA-TDNN, HuBERT Base, and WavLM Base+, showing that the method is not tied to one speaker encoder family.

## Quick start

### 1. Install

```bash
git clone https://github.com/j128djsj/NoiseLoRA-SV.git
cd NoiseLoRA-SV
python -m venv .venv
source .venv/bin/activate
```

Install a PyTorch and torchaudio build that matches your operating system and compute platform, then install the remaining dependencies:

```bash
pip install -r requirements.txt
```

On Windows, activate the environment with `.venv\Scripts\activate`.

### 2. Prepare data

Datasets and pretrained checkpoints are not bundled. Follow [Data Preparation](docs/data_preparation.md) to prepare:

- VoxCeleb1 speech and trial lists;
- disjoint MUSAN train/test noise splits;
- NonSpeech100 for out-of-domain evaluation;
- a clean ECAPA-TDNN teacher checkpoint.

Set the paths in `configs/noiselora_ecapa.yaml`. See the example [training list](lists/train_list.example.txt) and [verification trials](lists/trials.example.txt) for the expected column order.

### 3. Train

```bash
python main.py --config configs/noiselora_ecapa.yaml --mode train
```

The paper configuration uses 16 kHz audio, 3-second crops, 80-bin log-Mel features, dynamic 0–20 dB MUSAN mixing, and a 192-dimensional speaker embedding.

The default checkpoint is `outputs/checkpoints/last.pth`. To resume training with its optimizer and scheduler state, run

```bash
python main.py --config configs/noiselora_ecapa.yaml --mode train \
  --resume outputs/checkpoints/last.pth
```

### 4. Evaluate

```bash
# Clean trials
python main.py --config configs/noiselora_ecapa.yaml --mode eval \
  --condition clean --checkpoint /path/to/checkpoint.pth

# Seen MUSAN noise
python main.py --config configs/noiselora_ecapa.yaml --mode eval \
  --condition seen --noise-type babble --snr 10 \
  --checkpoint /path/to/checkpoint.pth

# Unseen NonSpeech100 noise
python main.py --config configs/noiselora_ecapa.yaml --mode eval \
  --condition unseen --snr 10 --checkpoint /path/to/checkpoint.pth
```

If `--snr` is omitted, evaluation runs the configured SNR list automatically. See [Reproduction Notes](docs/reproduction.md) for checkpoint validation, EER computation, and paper-aligned evaluation details.

## Repository map

| Path | Purpose |
| --- | --- |
| `src/noiselora_sv/models/` | ECAPA-TDNN, CRN, MS-NRH, MAGF, and noise-conditioned LoRA modules |
| `src/noiselora_sv/data/` | VoxCeleb loading, noise sampling, cropping, and audio preprocessing |
| `src/noiselora_sv/losses/` | AAM-Softmax, masked InfoNCE distillation, and noise reconstruction loss |
| `src/noiselora_sv/training/` | Task orchestration, data loading, logging, optimization, and scheduling |
| `src/noiselora_sv/utils/` | Configuration, checkpoints, metrics, summaries, and reproducibility helpers |
| `configs/` | Baseline and NoiseLoRA-SV experiment configurations |
| `docs/` | Data preparation and reproduction guidance |
| `assets/paper/` | Selected architecture figures and experimental tables from the manuscript |

## Reproduction notes

- Training and evaluation require explicit, non-overlapping MUSAN split directories.
- A valid clean teacher checkpoint is required when `loss.distill_weight > 0`.
- Full NoiseLoRA-SV evaluation checks coverage for the student, noise network, and C/S1/S2/S3 adapters; ECAPA-only checkpoints are rejected.
- EER uses tied-score grouping, explicit endpoints, linear interpolation at crossings, and finite-score validation.
- Results can vary slightly with dependency versions, hardware, seeds, and dataset preparation.

## Acknowledgements

The ECAPA-TDNN backbone is adapted from [TaoRuijie/ECAPA-TDNN](https://github.com/TaoRuijie/ECAPA-TDNN) under the MIT License. See [Third-Party Notices](THIRD_PARTY_NOTICES.md) and the preserved [upstream license](licenses/ECAPA-TDNN-MIT.txt).

## Citation

```bibtex
@inproceedings{gao2026noiselora,
  title     = {{NoiseLoRA-SV}: Hierarchical Noise-Conditioned Adaptation with Embedding Distillation for Robust Speaker Verification},
  author    = {Gao, Dai and Jiang, Chen and Liu, Sizhe and Zhang, Peng},
  booktitle = {Interspeech 2026},
  pages     = {414--418},
  year      = {2026},
  doi       = {10.21437/Interspeech.2026-64}
}
```

## License

The source code is released under the [MIT License](LICENSE). Selected manuscript figures and tables are provided for project documentation; see [NOTICE](NOTICE.md) for their separate status.
