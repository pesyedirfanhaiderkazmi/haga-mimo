# HAGA for Massive MIMO Beamforming

**Hybrid Adaptive Genetic Algorithm** for mmWave massive MIMO hybrid precoding.

This repository contains the **official source code** for the paper:

> **"Hybrid Adaptive Genetic Algorithm for Massive MIMO Beamforming: True Hybrid Precoding with MMSE Digital Stage"**  
> *Syed Irfan Haider Kazmi*  
> Zenedo, 06 Jun 2026  
> [![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.20568773.svg)](https://doi.org/10.5281/zenodo.20568773)*

---

## 📖 Overview

Millimetre‑wave massive MIMO systems use hybrid analogue‑digital precoding to reduce hardware cost. Optimising the analogue phase‑shifter network is a non‑convex problem. This code implements:

- **HAGA** (Hybrid Adaptive Genetic Algorithm) – a memetic algorithm with:
  - stagnation‑clamped adaptive mutation,
  - coordinate‑descent greedy refinement.
- **Plain GA** and **PSO** for baseline comparison.
- **MMSE digital precoder** (closed‑form).
- 3GPP‑like clustered mmWave channel model.

All results from the paper (sum‑rate, energy efficiency, statistical tests) are fully reproducible.

---

## 🚀 Getting Started

### Requirements

- Python 3.12 or later
- NumPy
- SciPy
- Matplotlib

Install them with pip:

```bash
pip install numpy scipy matplotlib
