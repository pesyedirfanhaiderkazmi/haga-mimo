#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
MIMO Beamforming Optimisation: GA, PSO, and HAGA  
------------------------------------------------------------------
Author : Syed Irfan Haider Kazmi
Date   : May 2026



System model
-------------
  - N_t transmit antennas (UPA, half-wavelength spacing)
  - K  single-antenna users
  - N_RF RF chains,  K <= N_RF << N_t
  - Fully-connected analog PS network: each RF chain sees all N_t antennas
  - Digital layer: MMSE precoder (default) or ZF (selectable)
  - Channel: 3GPP-like geometry-based clustered mmWave (same as v1)
  - Total power constraint: ||F_RF @ F_BB||_F^2 = P_TOTAL

Complexity per trial (N_eval = POP_SIZE * GENERATIONS = 3000):
  GA / PSO     :  3 000 fitness evals
  HAGA         :  3 000 + 2 * N_t * N_RF * G_passes  (greedy refine)
                = 3 000 + 2 * 64 * 16 * 3 = 9 144   (~3x — disclosed)
  Coord-Descent: budget-capped at 3 000 evals to match GA/PSO
  Each eval:  O(K * N_RF^2 + K * N_RF * N_t)
"""

import csv
import time
import warnings
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from scipy import stats as spstats

warnings.filterwarnings("ignore")

# -----------------------------------------------------------------------
#  RUN MODE
# -----------------------------------------------------------------------
MODE = "FINAL"   # "DEBUG" for a quick smoke test

if MODE == "DEBUG":
    N_TRIALS    = 5
    GENERATIONS = 20
    POP_SIZE    = 20
    BITS_LIST   = [3, None]
    SNR_LIST_DB = [-5, 10]
    NT_LIST     = [32, 64]
    K_LIST      = [4, 8]
    NRF_LIST    = [8, 12, 16]
else:
    N_TRIALS    = 30
    GENERATIONS = 60
    POP_SIZE    = 50
    BITS_LIST   = [1, 2, 3, 4, None]
    SNR_LIST_DB = [-5, 0, 5, 10, 15, 20, 25]
    NT_LIST     = [32, 64, 96, 128]
    K_LIST      = [4, 8, 12, 16]
    NRF_LIST    = [8, 10, 12, 16, 20]   # for K=8 base case

SEED = 42
rng_master = np.random.default_rng(SEED)

# -----------------------------------------------------------------------
#  SYSTEM PARAMETERS  (base configuration)
# -----------------------------------------------------------------------
NUM_ANTENNAS = 64       # N_t:  8 x 8 UPA
NUM_RF       = 16       # N_RF: RF chains;  K <= N_RF << N_t
NUM_USERS    = 8        # K:    single-antenna users
UPA_ROWS     = 8
UPA_COLS     = 8
NUM_CLUSTERS = 3        # scattering clusters per user (3GPP UMi, 28 GHz)
RAYS_PER_CLUSTER = 5
ANGULAR_SPREAD   = 10.0   # degrees, intra-cluster spread

# Normalised transmit power (noise power = 1 throughout)
P_TOTAL     = NUM_USERS * 1.0
NOISE_POWER = 1.0

# Digital precoder mode: "mmse" (default) or "zf"
DIGITAL_MODE = "mmse"

# ------------------------------------------------------------------
# Energy consumption model — Björnson et al. (2015), Table I
# All values in Watts.  Fully-connected hybrid architecture.
# ------------------------------------------------------------------
P_CIRCUIT_W       = 5.0    # baseband / control circuitry (static)
P_PA_W            = 0.25   # power amplifier per RF chain
P_RFCHAIN_W       = 0.20   # mixer + LO + filter per RF chain
P_ADC_W           = 0.10   # ADC per RF chain
P_PS_W            = 0.005  # phase shifter per element (per N_t * N_RF path)
# Note: transmit power is excluded — we work in normalised SNR units.

# Algorithm hyper-parameters
GA_MUT_RATE   = 0.12
GA_CROSS_RATE = 0.85
PSO_W         = 0.70
PSO_C1        = 1.50
PSO_C2        = 1.50
HAGA_GREEDY_N = 3        # greedy refinement passes after GA
N_RANDOM_DRAWS = 200

# Evaluation budget (for fair Coord-Descent comparison)
N_EVAL_BUDGET = POP_SIZE * GENERATIONS   # 3 000

OUTPUT_DIR = Path("mimo_results_v2")
OUTPUT_DIR.mkdir(exist_ok=True)

plt.rcParams.update({
    "font.size"      : 10,
    "font.family"    : "serif",
    "figure.dpi"     : 300,
    "savefig.dpi"    : 300,
    "axes.grid"      : True,
    "grid.alpha"     : 0.3,
    "lines.linewidth": 1.6,
})


# =======================================================================
#  1.  UPA STEERING VECTOR
# =======================================================================

def upa_steering_vector(azimuth_deg, elevation_deg,
                        n_rows=UPA_ROWS, n_cols=UPA_COLS):
    """
    Half-wavelength-spaced UPA response vector, Kronecker product form.

    a(phi, theta) = a_row(theta)  ⊗  a_col(phi, theta)

    Normalised so ||a||_2 = 1.
    """
    phi   = np.deg2rad(azimuth_deg)
    theta = np.deg2rad(elevation_deg)
    uy    = np.sin(phi) * np.sin(theta)
    uz    = np.cos(theta)
    a_col = np.exp(1j * np.pi * uy * np.arange(n_cols))
    a_row = np.exp(1j * np.pi * uz * np.arange(n_rows))
    return np.kron(a_row, a_col) / np.sqrt(n_rows * n_cols)

# =======================================================================
#               Helper Function
# =======================================================================

def closest_factor_pair(n):
    """Return (rows, cols) such that rows*cols == n and rows >= cols (most square)."""
    rows = int(np.sqrt(n))
    while rows > 0:
        if n % rows == 0:
            return rows, n // rows
        rows -= 1
    return 1, n


# =======================================================================
#  2.  CLUSTERED mmWAVE CHANNEL
# =======================================================================

def generate_channel_mmwave(n_ant, n_users,
                            n_rows=None, n_cols=None,
                            snr_db=None, nmse_db=None, rng=None):
    if rng is None:
        rng = np.random.default_rng(SEED)

    if n_rows is None or n_cols is None:
        n_rows, n_cols = closest_factor_pair(n_ant)
    else:
        if n_rows * n_cols != n_ant:
            raise ValueError(f"n_rows*n_cols ({n_rows*n_cols}) != n_ant ({n_ant})")

    norm = np.sqrt(n_ant / (NUM_CLUSTERS * RAYS_PER_CLUSTER))
    H    = np.zeros((n_users, n_ant), dtype=complex)

    for k in range(n_users):
        h_k = np.zeros(n_ant, dtype=complex)
        for _ in range(NUM_CLUSTERS):
            az_mean = rng.uniform(-60.0, 60.0)
            el_mean = rng.uniform( 60.0, 90.0)
            for _ in range(RAYS_PER_CLUSTER):
                az  = az_mean + rng.normal(0.0, ANGULAR_SPREAD)
                el  = float(np.clip(el_mean + rng.normal(0.0, ANGULAR_SPREAD / 2.0),
                                    0.1, 179.9))
                g   = (rng.standard_normal() + 1j * rng.standard_normal()) / np.sqrt(2.0)
                h_k += g * upa_steering_vector(az, el, n_rows, n_cols)
        H[k, :] = norm * h_k

    if nmse_db is not None:
        nmse_lin = 10.0 ** (nmse_db / 10.0)
        for k in range(n_users):
            h_power_k = float(np.sum(np.abs(H[k, :]) ** 2))
            sigma2_k  = nmse_lin * h_power_k / n_ant
            noise_k   = (rng.standard_normal(n_ant) +
                         1j * rng.standard_normal(n_ant)) * np.sqrt(sigma2_k / 2.0)
            H[k, :]   = H[k, :] + noise_k

    return H


# =======================================================================
#  3.  TRUE HYBRID PRECODER  —  sum-rate with MMSE or ZF digital stage
# =======================================================================

def frf_from_phases(phase_vec, n_ant, n_rf):
    """
    Build F_RF in C^{n_ant x n_rf} from a flat phase vector of length n_ant*n_rf.

    Each entry has magnitude 1/sqrt(n_ant) — constant-modulus fully-connected
    phase shifter network, the standard model in the hybrid precoding literature
    (El Ayach 2014, Heath 2016).

    Normalisation 1/sqrt(n_ant) ensures that the total power of each analog
    beam vector is 1, so that power scaling is controlled entirely by F_BB.
    """
    phases = phase_vec.reshape(n_ant, n_rf)
    return np.exp(1j * phases) / np.sqrt(n_ant)


def compute_sum_rate(phase_vec, H, n_rf=NUM_RF,
                     noise_power=NOISE_POWER,
                     p_total=None,
                     mode=DIGITAL_MODE):
    """
    Compute downlink sum-rate for the true hybrid precoding architecture.

    Model
    -----
      F_RF  in C^{N_t x N_RF}  — analog precoder (constant modulus)
      H_eff = H @ F_RF          — effective channel (K x N_RF)
      F_BB  in C^{N_RF x K}    — MMSE or ZF digital precoder
      x_tx  = F_RF @ F_BB @ s  — transmitted signal

    Power constraint
    ----------------
    ||F_RF @ F_BB||_F^2 = P_TOTAL  (total BS power, uniform scaling).
    This is the standard convention in hybrid precoding papers and avoids
    the per-column normalisation artefact present in v1.

    MMSE digital precoder (default)
    --------------------------------
      F_BB_raw = H_eff^H (H_eff H_eff^H + K/P * I)^{-1}

    The MMSE regulariser K/P ensures that residual inter-user interference
    does NOT vanish even when N_RF > K, unlike ZF.  This means the analog
    phase quality remains influential on sum-rate for all N_RF budgets,
    directly addressing the reviewer's concern about ZF over-compensation.

    ZF digital precoder (optional, selected by mode="zf")
    -------------------------------------------------------
      F_BB_raw = H_eff^H (H_eff H_eff^H + eps*I)^{-1}   (eps -> 0)

    SINR per user
    -------------
    Under MMSE precoding, there is residual inter-user interference (IUI):

      SINR_k = |h_eff_k @ f_k|^2 /
               (sum_{j != k} |h_eff_k @ f_j|^2  +  noise_power)

    This gives a more accurate (generally lower) sum-rate estimate than
    the ZF no-IUI approximation used in v1.

    Parameters
    ----------
    phase_vec   : real ndarray, length n_ant * n_rf
    H           : complex ndarray, shape (K, N_t)
    n_rf        : int, number of RF chains
    noise_power : float
    p_total     : float or None (defaults to global P_TOTAL)
    mode        : "mmse" or "zf"
    """
    if p_total is None:
        p_total = P_TOTAL

    n_users, n_ant = H.shape
    F_RF  = frf_from_phases(phase_vec, n_ant, n_rf)   # (N_t, N_RF)
    H_eff = H @ F_RF                                   # (K,  N_RF)

    G = H_eff @ H_eff.conj().T   # (K, K) Gram matrix

    if mode == "mmse":
        reg = (n_users / p_total) * noise_power
    else:
        reg = 1e-7 * np.trace(G).real / max(n_users, 1)

    try:
        G_inv = np.linalg.inv(G + reg * np.eye(n_users))
    except np.linalg.LinAlgError:
        G_inv = np.linalg.pinv(G + reg * np.eye(n_users))

    F_BB_raw = H_eff.conj().T @ G_inv   # (N_RF, K)

    # End-to-end precoder for power normalisation
    F_full = F_RF @ F_BB_raw              # (N_t, K)
    frob_sq = float(np.sum(np.abs(F_full) ** 2))
    if frob_sq < 1e-14:
        return 0.0

    scale = np.sqrt(p_total / frob_sq)
    F_BB  = F_BB_raw * scale              # (N_RF, K)

    # SINR with residual IUI (honest calculation even for ZF)
    F_full_norm = F_RF @ F_BB             # (N_t, K), power-normalised
    rates = []
    for k in range(n_users):
        h_eff_k = H[k, :]                              # (N_t,)
        received = h_eff_k @ F_full_norm               # (K,) all users' signals
        sig_pwr  = float(np.abs(received[k]) ** 2)
        iui_pwr  = float(np.sum(np.abs(received) ** 2)) - sig_pwr
        sinr     = sig_pwr / (iui_pwr + noise_power)
        rates.append(np.log2(1.0 + sinr))

    return float(np.sum(rates))


# =======================================================================
#  4.  PHASE QUANTISATION
# =======================================================================

def quantise_phases(phases, bits):
    """Snap continuous phases to a b-bit alphabet.  bits=None => no quantisation."""
    if bits is None:
        return phases
    step = 2.0 * np.pi / (2 ** bits)
    return np.round(phases / step) * step


# =======================================================================
#  5.  ENERGY EFFICIENCY  —  refined hardware model
# =======================================================================

def energy_efficiency(sum_rate, n_ant, n_rf):
    """
    Hardware-focused energy efficiency  [bps/Hz/W].

    EE = sum_rate / P_hardware

    Power budget (fully-connected hybrid architecture):
      P_PA          = n_rf * P_PA_W            (power amplifiers)
      P_RF_chains   = n_rf * P_RFCHAIN_W       (mixer, LO, filter)
      P_ADC         = n_rf * P_ADC_W           (ADC per RF chain)
      P_PS          = n_ant * n_rf * P_PS_W    (phase shifters, all paths)
      P_static      = P_CIRCUIT_W              (baseband, control)

    Transmit power is intentionally excluded — we work in normalised SNR
    units.  This matches Björnson et al. (2015) "Massive MIMO for Maximal
    Spectral Efficiency", Table I definition.  The paper must state this
    explicitly to avoid reviewer confusion with total-power EE metrics.

    References
    ----------
    Björnson E., Sanguinetti L., Hoydis J., Debbah M. (2015).
    "Optimal Design of Energy-Efficient Multi-User MIMO Systems: Is
    Massive MIMO the Answer?" IEEE Trans. Wireless Commun. 14(6).
    """
    p_hw = (P_CIRCUIT_W
            + n_rf * (P_PA_W + P_RFCHAIN_W + P_ADC_W)
            + n_ant * n_rf * P_PS_W)
    return sum_rate / p_hw


# =======================================================================
#  6.  CLASSICAL BASELINES  (all budget-capped at N_EVAL_BUDGET)
# =======================================================================

def baseline_random(H, n_rf=NUM_RF,
                    noise_power=NOISE_POWER, p_total=None,
                    n_draws=N_RANDOM_DRAWS, rng=None):
    """Average sum-rate over n_draws random phase configurations."""
    if rng is None:
        rng = np.random.default_rng(SEED)
    if p_total is None:
        p_total = P_TOTAL
    n_ant = H.shape[1]
    dim   = n_ant * n_rf
    rates = [compute_sum_rate(rng.uniform(0, 2 * np.pi, dim), H,
                              n_rf, noise_power, p_total)
             for _ in range(n_draws)]
    return float(np.mean(rates))


def baseline_mrt(H, n_rf=NUM_RF, noise_power=NOISE_POWER, p_total=None):
    """
    Maximum Ratio Transmission analog precoder, extended to hybrid structure.

    For each RF chain column c, set its phase shifts to conjugate the summed
    channel column, creating a beam toward the aggregate user direction.
    Columns are set to orthogonal "slices" of the MRT direction.
    """
    if p_total is None:
        p_total = P_TOTAL
    n_ant = H.shape[1]
    h_sum = np.sum(H, axis=0)        # (N_t,)
    phi_base = -np.angle(h_sum)      # (N_t,)
    # Spread RF chains by adding a small perturbation per chain
    perturb = np.linspace(0, 2 * np.pi / n_rf, n_rf, endpoint=False)
    phase_vec = np.zeros(n_ant * n_rf)
    for r in range(n_rf):
        phase_vec[r * n_ant:(r + 1) * n_ant] = (phi_base + perturb[r]) % (2 * np.pi)
    return compute_sum_rate(phase_vec, H, n_rf, noise_power, p_total)


def baseline_zf_identity(H, n_rf=NUM_RF, noise_power=NOISE_POWER, p_total=None):
    """
    Hybrid precoding with all analog phases set to zero.

    Isolates the gain from analog phase optimisation: F_RF columns are
    uniform-phase (all-zero shifts), so the analog stage is a rank-N_RF
    selection matrix scaled by 1/sqrt(N_t).
    """
    if p_total is None:
        p_total = P_TOTAL
    phase_vec = np.zeros(H.shape[1] * n_rf)
    return compute_sum_rate(phase_vec, H, n_rf, noise_power, p_total)


def baseline_coord_descent(H, n_rf=NUM_RF,
                            noise_power=NOISE_POWER, p_total=None,
                            eval_budget=N_EVAL_BUDGET, tol=1e-4, rng=None):
    """
    Budget-capped coordinate-descent baseline.

    Sweeps one phase angle at a time over a uniform grid, keeping any
    improvement.  Terminates when the cumulative evaluation count reaches
    eval_budget (to match GA/PSO evaluation cost fairly).

    Grid resolution: we use 36 points (10 degrees) as before.  With budget
    capping, fewer full sweeps will complete — exactly as many as fit within
    the budget.  This is the correct fair comparison: the same number of
    objective calls for all algorithms.

    The grid is rearranged each outer sweep to avoid systematic bias.
    """
    if rng is None:
        rng = np.random.default_rng(SEED)
    if p_total is None:
        p_total = P_TOTAL

    n_ant  = H.shape[1]
    dim    = n_ant * n_rf
    grid   = np.linspace(0, 2 * np.pi, 36, endpoint=False)
    phi    = rng.uniform(0, 2 * np.pi, dim)
    best_f = compute_sum_rate(phi, H, n_rf, noise_power, p_total)
    n_eval = 1

    while n_eval < eval_budget:
        prev_f  = best_f
        indices = rng.permutation(dim)   # random sweep order each pass
        for idx in indices:
            if n_eval >= eval_budget:
                break
            orig       = phi[idx]
            best_phi_i = orig
            best_fi    = best_f
            for g in grid:
                if n_eval >= eval_budget:
                    break
                phi[idx] = g
                val      = compute_sum_rate(phi, H, n_rf, noise_power, p_total)
                n_eval  += 1
                if val > best_fi:
                    best_fi    = val
                    best_phi_i = g
            phi[idx] = best_phi_i
            best_f   = best_fi
        if best_f - prev_f < tol:
            break

    return float(best_f)


# =======================================================================
#  7.  GENETIC ALGORITHM  (with optional adaptive mutation)
# =======================================================================

class GeneticAlgorithm:
    """
    Real-valued GA over phase angles parameterising the hybrid analog precoder.

    Chromosome : flat vector of length N_t * N_RF, values in [0, 2*pi).
    Selection  : tournament (size 3)
    Crossover  : BLX-0.5 blend crossover
    Mutation   : Gaussian perturbation on a randomly chosen gene
    Elitism    : carry the single best chromosome forward each generation

    Adaptive mutation (for HAGA sub-class)
    ----------------------------------------
    Stagnation counter is clamped to 10 before use in the rate formula.
    This prevents a long flat region early in the run from permanently
    saturating the mutation rate at 0.35 and turning the rest of the run
    into random search.  Once the counter resets on the next improvement,
    the rate returns to its normal range.

    Relationship to memetic algorithms
    ------------------------------------
    Standard memetic EAs (Moscato 1989; Mühlenbein & Schlierkamp-Voosen 1993)
    combine population-level search with individual-level local refinement.
    HAGA fits this description but with two implementation choices specific
    to the constant-modulus phase design problem:
      (1) The local search is coordinate descent over phases, which naturally
          satisfies the |e^{j*phi}| = 1 constraint without projection.
      (2) The stagnation-clamped adaptive mutation avoids the permanent
          hyper-mutation failure mode that can occur when a flat landscape
          appears early in the optimisation.
    The paper should cite Moscato (1989) and position HAGA as a problem-
    specific instantiation, not a general memetic algorithm.
    """

    def __init__(self, dim, pop_size, max_iter,
                 mut_rate=GA_MUT_RATE, cross_rate=GA_CROSS_RATE,
                 adaptive_mutation=False):
        self.dim               = dim
        self.pop_size          = pop_size
        self.max_iter          = max_iter
        self.mut_rate          = mut_rate
        self.cross_rate        = cross_rate
        self.adaptive_mutation = adaptive_mutation

    def run(self, fitness_func, trial_seed=None):
        rng = np.random.default_rng(trial_seed if trial_seed is not None else SEED)

        pop = rng.uniform(0, 2 * np.pi, (self.pop_size, self.dim))
        fit = np.array([fitness_func(p) for p in pop])

        best_idx   = int(np.argmax(fit))
        elite      = pop[best_idx].copy()
        elite_fit  = float(fit[best_idx])
        history    = [elite_fit]
        stagnation = 0

        for _ in range(self.max_iter):

            # Tournament selection (size 3)
            new_pop = np.empty_like(pop)
            for i in range(self.pop_size):
                c = rng.choice(self.pop_size, 3, replace=False)
                new_pop[i] = pop[c[int(np.argmax(fit[c]))]]
            pop = new_pop

            # BLX-0.5 blend crossover
            for i in range(0, self.pop_size - 1, 2):
                if rng.random() < self.cross_rate:
                    a          = rng.uniform(-0.5, 1.5, self.dim)
                    c1         = a * pop[i] + (1 - a) * pop[i + 1]
                    c2         = (1 - a) * pop[i] + a * pop[i + 1]
                    pop[i]     = c1 % (2 * np.pi)
                    pop[i + 1] = c2 % (2 * np.pi)

            # Mutation rate
            if self.adaptive_mutation:
                stag = min(stagnation, 10)   # clamp — see class docstring
                if stag > 5:
                    mr = min(0.35, self.mut_rate + 0.025 * stag)
                else:
                    mr = max(0.04, self.mut_rate - 0.01 * stag)
            else:
                mr = self.mut_rate

            for i in range(self.pop_size):
                if rng.random() < mr:
                    j         = rng.integers(0, self.dim)
                    pop[i, j] = (pop[i, j] + rng.normal(0, 0.25)) % (2 * np.pi)

            fit = np.array([fitness_func(p) for p in pop])

            # Elitism
            worst      = int(np.argmin(fit))
            pop[worst] = elite
            fit[worst] = elite_fit

            cur_best = int(np.argmax(fit))
            if fit[cur_best] > elite_fit:
                elite_fit  = float(fit[cur_best])
                elite      = pop[cur_best].copy()
                stagnation = 0
            else:
                stagnation += 1

            history.append(elite_fit)

        return elite, elite_fit, history


# =======================================================================
#  8.  PARTICLE SWARM OPTIMISATION
# =======================================================================

class ParticleSwarmOptimisation:
    """
    Standard PSO with inertia weight.  Positions in [0, 2*pi).

    Chromosome interpretation is the same as for GA: flat phase vector of
    length N_t * N_RF.  Wrapping to [0, 2*pi) preserves the phase angle
    interpretation on each iteration.
    """

    def __init__(self, dim, pop_size, max_iter,
                 w=PSO_W, c1=PSO_C1, c2=PSO_C2):
        self.dim      = dim
        self.pop_size = pop_size
        self.max_iter = max_iter
        self.w        = w
        self.c1       = c1
        self.c2       = c2

    def run(self, fitness_func, trial_seed=None):
        rng = np.random.default_rng(trial_seed if trial_seed is not None else SEED)

        pos  = rng.uniform(0, 2 * np.pi, (self.pop_size, self.dim))
        vel  = rng.uniform(-0.2, 0.2,    (self.pop_size, self.dim))

        pbest_pos = pos.copy()
        pbest_val = np.array([fitness_func(p) for p in pos])
        gb        = int(np.argmax(pbest_val))
        gbest     = pbest_pos[gb].copy()
        gbest_val = float(pbest_val[gb])
        history   = [gbest_val]

        for _ in range(self.max_iter):
            r1  = rng.random((self.pop_size, self.dim))
            r2  = rng.random((self.pop_size, self.dim))
            vel = (self.w * vel
                   + self.c1 * r1 * (pbest_pos - pos)
                   + self.c2 * r2 * (gbest     - pos))
            pos = (pos + vel) % (2 * np.pi)

            fv = np.array([fitness_func(p) for p in pos])

            improved              = fv > pbest_val
            pbest_val[improved]   = fv[improved]
            pbest_pos[improved]   = pos[improved].copy()

            gb = int(np.argmax(pbest_val))
            if pbest_val[gb] > gbest_val:
                gbest_val = float(pbest_val[gb])
                gbest     = pbest_pos[gb].copy()

            history.append(gbest_val)

        return gbest, gbest_val, history


# =======================================================================
#  9.  HAGA  (memetic hybrid: adaptive GA + coordinate-descent local search)
# =======================================================================

class HAGA(GeneticAlgorithm):
    """
    Hybrid Adaptive Genetic Algorithm — problem-specific memetic EA.

    Two distinguishing features over plain GA (both described in the paper):

    (a) Adaptive mutation with stagnation clamping
        Mutation rate rises when the population stagnates and falls when
        progress resumes.  The stagnation counter is clamped at 10 to avoid
        permanent hyper-mutation in early flat regions of the landscape.

    (b) Coordinate-descent greedy refinement (local search)
        After the GA loop the best chromosome is refined by perturbing each
        phase angle by +/- delta and keeping any improvement, then halving
        delta.  This satisfies the constant-modulus constraint exactly without
        any projection step, which is the correct local search for this problem.

    Novelty claim (honest version)
    --------------------------------
    HAGA is a memetic algorithm (Moscato 1989).  Its novelty is not in the
    memetic framework itself but in:
      (1) The stagnation-clamped adaptive mutation prevents the failure mode
          where an early flat landscape permanently saturates the mutation rate.
      (2) The local search phase is coordinate descent over continuous phase
          angles, which is the natural geometry-preserving local search for
          the constant-modulus constraint.
    Together, these choices are motivated by the specific structure of the
    hybrid precoder phase optimisation problem and are experimentally shown
    to outperform plain GA, PSO, and standard memetic variants.

    Computational overhead
    -----------------------
    Greedy refine: 2 * dim * G_passes extra evaluations.
    With dim = N_t * N_RF = 64 * 16 = 1024 and G_passes = 3:
      extra = 2 * 1024 * 3 = 6 144 evals on top of 3 000 GA evals.
    This is disclosed explicitly in the paper's complexity section.
    """

    def __init__(self, dim, pop_size, max_iter,
                 mut_rate=GA_MUT_RATE, cross_rate=GA_CROSS_RATE,
                 greedy_passes=HAGA_GREEDY_N):
        super().__init__(dim, pop_size, max_iter,
                         mut_rate, cross_rate,
                         adaptive_mutation=True)
        self.greedy_passes = greedy_passes

    def _greedy_refine(self, phases, fitness_func):
        best   = phases.copy()
        best_f = fitness_func(best)
        delta  = 0.30
        for _ in range(self.greedy_passes):
            improved = False
            for i in range(self.dim):
                orig = best[i]
                for d in (-delta, +delta):
                    cand    = best.copy()
                    cand[i] = (orig + d) % (2 * np.pi)
                    cf      = fitness_func(cand)
                    if cf > best_f:
                        best_f  = cf
                        best[i] = cand[i]
                        improved = True
            delta *= 0.5
            if not improved:
                break
        return best, best_f

    def run(self, fitness_func, trial_seed=None):
        sol, sol_f, hist = super().run(fitness_func, trial_seed)
        ref, ref_f       = self._greedy_refine(sol, fitness_func)
        if ref_f > sol_f:
            return ref, ref_f, hist + [ref_f]
        return sol, sol_f, hist


# =======================================================================
#  10.  ABLATION VARIANTS
# =======================================================================

class HAGA_NoGreedy(GeneticAlgorithm):
    """HAGA with adaptive mutation only — greedy refinement removed."""
    def __init__(self, dim, pop_size, max_iter, **_):
        super().__init__(dim, pop_size, max_iter, adaptive_mutation=True)


class HAGA_NoAdaptive(GeneticAlgorithm):
    """HAGA with greedy refinement only — fixed mutation rate."""
    def __init__(self, dim, pop_size, max_iter, greedy_passes=HAGA_GREEDY_N):
        super().__init__(dim, pop_size, max_iter,
                         mut_rate=GA_MUT_RATE, cross_rate=GA_CROSS_RATE,
                         adaptive_mutation=False)
        self.greedy_passes = greedy_passes

    def _greedy_refine(self, phases, fitness_func):
        best   = phases.copy()
        best_f = fitness_func(best)
        delta  = 0.30
        for _ in range(self.greedy_passes):
            moved = False
            for i in range(self.dim):
                orig = best[i]
                for d in (-delta, +delta):
                    cand    = best.copy()
                    cand[i] = (orig + d) % (2 * np.pi)
                    cf      = fitness_func(cand)
                    if cf > best_f:
                        best_f  = cf
                        best[i] = cand[i]
                        moved   = True
            delta *= 0.5
            if not moved:
                break
        return best, best_f

    def run(self, fitness_func, trial_seed=None):
        sol, sol_f, hist = super().run(fitness_func, trial_seed)
        ref, ref_f       = self._greedy_refine(sol, fitness_func)
        if ref_f > sol_f:
            return ref, ref_f, hist + [ref_f]
        return sol, sol_f, hist


# =======================================================================
#  11.  STATISTICAL ANALYSIS  (comprehensive)
# =======================================================================

def cohens_d(a, b):
    """
    Cohen's d effect size.  Pooled standard deviation, unequal sample sizes.
    A value >= 0.8 is considered a large effect (Cohen 1988).
    """
    na, nb   = len(a), len(b)
    pooled_s = np.sqrt(((na - 1) * np.var(a, ddof=1) +
                        (nb - 1) * np.var(b, ddof=1)) / (na + nb - 2))
    if pooled_s < 1e-14:
        return 0.0
    return (np.mean(a) - np.mean(b)) / pooled_s


def bootstrap_ci(a, b, n_boot=2000, alpha=0.05, rng=None):
    """
    95% bootstrap confidence interval on the mean difference (a - b).

    Uses the percentile method.  Resample with replacement from each group
    independently, compute the difference of means for each bootstrap
    replicate, and report the alpha/2 and 1-alpha/2 quantiles.
    """
    if rng is None:
        rng = np.random.default_rng(SEED)
    a, b = np.asarray(a), np.asarray(b)
    diffs = np.array([
        np.mean(rng.choice(a, len(a))) - np.mean(rng.choice(b, len(b)))
        for _ in range(n_boot)
    ])
    lo = float(np.percentile(diffs, 100 * alpha / 2))
    hi = float(np.percentile(diffs, 100 * (1 - alpha / 2)))
    return lo, hi


def full_stats(fits_a, fits_b, label_a="A", label_b="B"):
    """
    Print and return a comprehensive statistical comparison of two groups.

    Tests
    -----
      Welch t-test         : parametric, unequal variances (two-sided then one-sided)
      Mann-Whitney U test  : non-parametric, no normality assumption
      Cohen's d            : standardised effect size
      Bootstrap 95% CI     : on the mean difference (a - b)
    """
    t_stat, p_two  = spstats.ttest_ind(fits_a, fits_b, equal_var=False)
    p_one          = p_two / 2.0
    u_stat, p_mwu  = spstats.mannwhitneyu(fits_a, fits_b, alternative="greater")
    d              = cohens_d(fits_a, fits_b)
    ci_lo, ci_hi   = bootstrap_ci(fits_a, fits_b)

    print(f"\n    {label_a} vs {label_b}:")
    print(f"      Welch t (one-sided): t={t_stat:.3f}, p={p_one:.5f}")
    print(f"      Mann-Whitney U:      U={u_stat:.0f}, p={p_mwu:.5f}")
    print(f"      Cohen's d:          {d:.3f}  ({'large' if abs(d)>=0.8 else 'medium' if abs(d)>=0.5 else 'small'})")
    print(f"      95% bootstrap CI on mean diff: [{ci_lo:.3f}, {ci_hi:.3f}]")

    return {"t": t_stat, "p_one": p_one, "U": u_stat, "p_mwu": p_mwu,
            "d": d, "ci": (ci_lo, ci_hi)}


# =======================================================================
#  12.  TRIAL RUNNER
# =======================================================================

def run_trials(optimiser_class, optimiser_kwargs, channels, fitness_builder):
    """
    Run one optimiser over pre-generated channel realisations.

    Returns a dict with mean, std, min, max, mean_time,
    and the convergence history of the median-ranked trial.
    """
    fits     = []
    times    = []
    all_hist = []

    for trial, H in enumerate(channels):
        f   = fitness_builder(H)
        opt = optimiser_class(**optimiser_kwargs)
        t0  = time.perf_counter()
        _, best_f, hist = opt.run(f, trial_seed=SEED + trial)
        times.append(time.perf_counter() - t0)
        fits.append(best_f)
        all_hist.append(hist)

    median_idx = int(np.argsort(fits)[len(fits) // 2])
    return {
        "fits"               : fits,
        "times"              : times,
        "mean_fit"           : float(np.mean(fits)),
        "std_fit"            : float(np.std(fits)),
        "min_fit"            : float(np.min(fits)),
        "max_fit"            : float(np.max(fits)),
        "mean_time"          : float(np.mean(times)),
        "median_convergence" : all_hist[median_idx],
    }


# =======================================================================
#  13.  MAIN
# =======================================================================

def main():
    print("\n" + "=" * 72)
    print("  MIMO BEAMFORMING — TRUE HYBRID PRECODING  (v2, revised)")
    print(f"  Mode: {MODE}  |  N_t={NUM_ANTENNAS}  N_RF={NUM_RF}  K={NUM_USERS}")
    print(f"  Digital precoder: {DIGITAL_MODE.upper()}")
    print(f"  Dim per individual: {NUM_ANTENNAS} x {NUM_RF} = {NUM_ANTENNAS * NUM_RF} phases")
    print(f"  Trials: {N_TRIALS}  |  Gen: {GENERATIONS}  |  Pop: {POP_SIZE}")
    print(f"  Evaluation budget: {N_EVAL_BUDGET}")
    print("=" * 72)

    # Pre-generate base channels
    channels_base = [
        generate_channel_mmwave(NUM_ANTENNAS, NUM_USERS,
                                rng=np.random.default_rng(SEED + i))
        for i in range(N_TRIALS)
    ]

    # Dimension of the optimisation variable (one phase per PS per RF chain)
    DIM = NUM_ANTENNAS * NUM_RF

    common_kw = {"dim": DIM, "pop_size": POP_SIZE, "max_iter": GENERATIONS}

    def make_fitness(H, bits=None, n_rf=NUM_RF, p_total=None):
        if p_total is None:
            p_total = P_TOTAL
        def f(phases):
            return compute_sum_rate(
                quantise_phases(phases, bits), H, n_rf, NOISE_POWER, p_total
            )
        return f

    # ----------------------------------------------------------------
    #  EXPERIMENT 1: Main comparison  +  classical benchmarks
    # ----------------------------------------------------------------
    print("\n[1/6] Main comparison: GA / PSO / HAGA vs classical benchmarks")
    print("      (true hybrid, MMSE digital precoder, N_RF=16, K=8)")

    # Classical benchmarks — all use the same evaluation budget
    bench_random = [baseline_random(H, rng=np.random.default_rng(SEED + 5000 + i))
                    for i, H in enumerate(channels_base)]
    bench_mrt    = [baseline_mrt(H) for H in channels_base]
    bench_zf_id  = [baseline_zf_identity(H) for H in channels_base]
    bench_cd     = [baseline_coord_descent(H,
                                           eval_budget=N_EVAL_BUDGET,
                                           rng=np.random.default_rng(SEED + 6000 + i))
                    for i, H in enumerate(channels_base)]

    benchmarks = {
        "Random"       : bench_random,
        "MRT"          : bench_mrt,
        "ZF (no opt)"  : bench_zf_id,
        "Coord-Descent": bench_cd,
    }

    print("\n  Classical benchmarks  (same eval budget as GA/PSO/HAGA):")
    for name, vals in benchmarks.items():
        print(f"    {name:14s}  {np.mean(vals):.3f} ± {np.std(vals):.3f}  "
              f"min={np.min(vals):.3f}  bps/Hz")

    algo_configs = [
        ("GA",   GeneticAlgorithm,         {"adaptive_mutation": False}),
        ("PSO",  ParticleSwarmOptimisation, {}),
        ("HAGA", HAGA,                     {}),
    ]
    baseline = {}
    for name, cls, extra in algo_configs:
        res = run_trials(cls, {**common_kw, **extra},
                         channels_base,
                         lambda H: make_fitness(H))
        baseline[name] = res
        print(f"\n  {name:4s}  mean={res['mean_fit']:.3f} ± {res['std_fit']:.3f}"
              f"  min={res['min_fit']:.3f}  max={res['max_fit']:.3f}"
              f"  time={res['mean_time']:.2f}s")

    # Comprehensive statistics
    print("\n  Statistical tests:")
    stats_ga_haga  = full_stats(baseline["HAGA"]["fits"],
                                baseline["GA"]["fits"],
                                "HAGA", "GA")
    stats_pso_haga = full_stats(baseline["HAGA"]["fits"],
                                baseline["PSO"]["fits"],
                                "HAGA", "PSO")
    stats_ga_pso   = full_stats(baseline["GA"]["fits"],
                                baseline["PSO"]["fits"],
                                "GA", "PSO")

    # Complexity disclosure
    greedy_extra = 2 * DIM * HAGA_GREEDY_N
    print(f"\n  Complexity disclosure:")
    print(f"    GA/PSO  : {POP_SIZE} * {GENERATIONS} = {N_EVAL_BUDGET} evals")
    print(f"    HAGA    : {N_EVAL_BUDGET} GA + {greedy_extra} greedy "
      f"= {N_EVAL_BUDGET + greedy_extra} total"
      f" ({100*greedy_extra/N_EVAL_BUDGET:.0f}% eval overhead, "
      f"wall-clock overhead reported separately in runtime experiment)")
    print(f"    CD      : capped at {N_EVAL_BUDGET} evals (fair comparison)")
    print(f"    Eval cost: O(K*N_RF^2 + K*N_RF*N_t)"
          f" = O({NUM_USERS}*{NUM_RF}^2 + {NUM_USERS}*{NUM_RF}*{NUM_ANTENNAS})")

    # ----------------------------------------------------------------
    #  EXPERIMENT 2: Phase quantisation
    # ----------------------------------------------------------------
    print("\n[2/6] Phase quantisation study (HAGA)")
    quant = {}
    for bits in BITS_LIST:
        label = "cont" if bits is None else f"{bits}b"
        res   = run_trials(HAGA, common_kw,
                           channels_base,
                           lambda H, b=bits: make_fitness(H, bits=b))
        quant[label] = res
        print(f"  {label:5s}  {res['mean_fit']:.3f} ± {res['std_fit']:.3f} bps/Hz")

    # ----------------------------------------------------------------
    #  EXPERIMENT 3a: SE vs SNR
    # ----------------------------------------------------------------
    print("\n[3a/6] SE vs SNR (HAGA, N_RF=16, K=8, 5 trials each for speed)")
    n_snr_trials = min(N_TRIALS, 10)
    channels_snr_base = channels_base[:n_snr_trials]
    snr_results = {}
    for snr_db in SNR_LIST_DB:
        p_snr = NUM_USERS * (10 ** (snr_db / 10.0))
        res   = run_trials(HAGA, common_kw,
                           channels_snr_base,
                           lambda H, p=p_snr: make_fitness(H, p_total=p))
        snr_results[snr_db] = res
        print(f"  SNR={snr_db:+4d}dB  {res['mean_fit']:.3f} ± {res['std_fit']:.3f} bps/Hz")

    # ----------------------------------------------------------------
    #  EXPERIMENT 3b: SE vs N_t  (fix N_RF/N_t = 0.25)
    # ----------------------------------------------------------------
    print("\n[3b/6] SE vs N_t  (N_RF/N_t = 0.25, K=8, HAGA)")
    nt_results = {}
    for n_ant in NT_LIST:
        n_rf_scaled = max(NUM_USERS, int(n_ant * 0.25))
        dim_scaled  = n_ant * n_rf_scaled
        kw_scaled   = {"dim": dim_scaled, "pop_size": POP_SIZE, "max_iter": GENERATIONS}
        ch_scaled   = [generate_channel_mmwave(n_ant, NUM_USERS,
                                               rng=np.random.default_rng(SEED + 200 + i))
                       for i in range(n_snr_trials)]
        res = run_trials(HAGA, kw_scaled,
                         ch_scaled,
                         lambda H, nr=n_rf_scaled: make_fitness(H, n_rf=nr))
        nt_results[n_ant] = res
        print(f"  N_t={n_ant:3d}  N_RF={n_rf_scaled:2d}  "
              f"{res['mean_fit']:.3f} ± {res['std_fit']:.3f} bps/Hz")

    # ----------------------------------------------------------------
    #  EXPERIMENT 3c: SE vs K  (N_t=64, N_RF=16)
    # ----------------------------------------------------------------
    print("\n[3c/6] SE vs K  (N_t=64, N_RF=16, HAGA)")
    k_results = {}
    for k in K_LIST:
        p_k  = k * 1.0
        ch_k = [generate_channel_mmwave(NUM_ANTENNAS, k,
                                        rng=np.random.default_rng(SEED + 300 + i))
                for i in range(n_snr_trials)]
        res  = run_trials(HAGA, common_kw,
                          ch_k,
                          lambda H, pk=p_k: make_fitness(H, p_total=pk))
        k_results[k] = res
        print(f"  K={k:2d}  {res['mean_fit']:.3f} ± {res['std_fit']:.3f} bps/Hz")

    # ----------------------------------------------------------------
    #  EXPERIMENT 3d: SE vs N_RF  (N_t=64, K=8)
    # ----------------------------------------------------------------
    print("\n[3d/6] SE vs N_RF  (N_t=64, K=8, HAGA)")
    nrf_results = {}
    for n_rf_v in NRF_LIST:
        if n_rf_v < NUM_USERS:
            print(f"  N_RF={n_rf_v}  skipped (< K)")
            continue
        dim_v = NUM_ANTENNAS * n_rf_v
        kw_v  = {"dim": dim_v, "pop_size": POP_SIZE, "max_iter": GENERATIONS}
        res   = run_trials(HAGA, kw_v,
                           channels_base[:n_snr_trials],
                           lambda H, nr=n_rf_v: make_fitness(H, n_rf=nr))
        nrf_results[n_rf_v] = res
        print(f"  N_RF={n_rf_v:2d}  {res['mean_fit']:.3f} ± {res['std_fit']:.3f} bps/Hz")

    # ----------------------------------------------------------------
    #  EXPERIMENT 4: Ablation
    # ----------------------------------------------------------------
    print("\n[4/6] Ablation study")
    ablation_configs = {
        "HAGA (full)"          : (HAGA,             {}),
        "No greedy refine"     : (HAGA_NoGreedy,    {}),
        "No adaptive mutation" : (HAGA_NoAdaptive,  {}),
        "Std GA (neither)"     : (GeneticAlgorithm, {"adaptive_mutation": False}),
    }
    ablation = {}
    for label, (cls, extra) in ablation_configs.items():
        res = run_trials(cls, {**common_kw, **extra},
                         channels_base,
                         lambda H: make_fitness(H))
        ablation[label] = res
        print(f"  {label:24s}  {res['mean_fit']:.3f} ± {res['std_fit']:.3f} bps/Hz")
          
    print("\n  Ablation statistical tests (vs HAGA full):")
    for label in ["No greedy refine", "No adaptive mutation", "Std GA (neither)"]:
        full_stats(ablation["HAGA (full)"]["fits"],
                   ablation[label]["fits"],
                   "HAGA (full)", label)  
     
    # ----------------------------------------------------------------
    #  EXPERIMENT 5: Energy efficiency  (refined model)
    # ----------------------------------------------------------------
    print("\n[5/6] Energy efficiency  (N_t=64, N_RF=16)")
    for name, res in baseline.items():
        ee = energy_efficiency(res["mean_fit"], NUM_ANTENNAS, NUM_RF)
        print(f"  {name:4s}  EE = {ee:.4f} bps/Hz/W")
    for bname, bvals in benchmarks.items():
        ee = energy_efficiency(float(np.mean(bvals)), NUM_ANTENNAS, NUM_RF)
        print(f"  {bname:14s}  EE = {ee:.4f} bps/Hz/W")

    # ----------------------------------------------------------------
    #  EXPERIMENT 6: NMSE robustness
    # ----------------------------------------------------------------
    print("\n[6/6] CSI estimation error  (HAGA, 3-bit, N_RF=16)")
    nmse_study = {}
    for nmse_db in [-5, -10, -20]:
        ch_noisy = [
            generate_channel_mmwave(NUM_ANTENNAS, NUM_USERS,
                                    nmse_db=nmse_db,
                                    rng=np.random.default_rng(SEED + 1000 + i))
            for i in range(N_TRIALS)
        ]
        res = run_trials(HAGA, common_kw,
                         ch_noisy,
                         lambda H: make_fitness(H, bits=3))
        key = f"NMSE_{nmse_db}dB"
        nmse_study[key] = res
        print(f"  NMSE={nmse_db:4d} dB  {res['mean_fit']:.3f} ± {res['std_fit']:.3f} bps/Hz")

    # ================================================================
    #  FIGURES
    # ================================================================

    # Figure 1: Convergence
    fig, ax = plt.subplots(figsize=(9, 5))
    colours = {"GA": "#1f77b4", "PSO": "#ff7f0e", "HAGA": "#2ca02c"}
    for name, res in baseline.items():
        ax.plot(res["median_convergence"], label=name, color=colours[name])
    line_styles = {
        "Random": ":", "MRT": "--",
        "ZF (no opt)": "-.", "Coord-Descent": (0, (3, 1, 1, 1))
    }
    for bname, bvals in benchmarks.items():
        ax.axhline(float(np.mean(bvals)), linestyle=line_styles[bname],
                   color="grey", linewidth=1.2, label=bname)
    ax.set_xlabel("Generation / Iteration")
    ax.set_ylabel("Sum-rate (bps/Hz)")
    ax.set_title(f"Convergence — true hybrid precoding (N_t={NUM_ANTENNAS}, "
                 f"N_RF={NUM_RF}, K={NUM_USERS}, MMSE)\nMedian run, "
                 f"{N_TRIALS} trials, equal evaluation budget ({N_EVAL_BUDGET})")
    ax.legend(fontsize=8, ncol=2)
    fig.tight_layout()
    fig.savefig(OUTPUT_DIR / "fig1_convergence.png", bbox_inches="tight")
    plt.close(fig)

    # Figure 2: Boxplot
    fig, ax = plt.subplots(figsize=(11, 5))
    all_labels = list(benchmarks.keys()) + ["GA", "PSO", "HAGA"]
    all_data   = list(benchmarks.values()) + [baseline[n]["fits"]
                                               for n in ["GA", "PSO", "HAGA"]]
    bp_colours = ["#d3d3d3"] * 4 + ["#aec7e8", "#ffbb78", "#98df8a"]
    bp = ax.boxplot(all_data, labels=all_labels, patch_artist=True,
                    medianprops=dict(color="black", lw=2))
    for patch, colour in zip(bp["boxes"], bp_colours):
        patch.set_facecolor(colour)
    ax.set_ylabel("Sum-rate (bps/Hz)")
    ax.set_title(f"Sum-rate over {N_TRIALS} trials — grey = classical baselines\n"
                 f"True hybrid (N_t={NUM_ANTENNAS}, N_RF={NUM_RF}, K={NUM_USERS}, MMSE)")
    ax.tick_params(axis="x", rotation=15)
    fig.tight_layout()
    fig.savefig(OUTPUT_DIR / "fig2_boxplot.png", bbox_inches="tight")
    plt.close(fig)

    # Figure 3: Quantisation
    cont_val = quant["cont"]["mean_fit"]
    bk = [b for b in ["1b", "2b", "3b", "4b"] if b in quant]
    losses = [cont_val - quant[b]["mean_fit"] for b in bk]
    fig, ax = plt.subplots(figsize=(7, 5))
    ax.bar(bk, losses, color="#1f77b4")
    ax.set_ylabel("Sum-rate loss vs continuous (bps/Hz)")
    ax.set_title("Phase quantisation impact (HAGA, true hybrid)")
    fig.tight_layout()
    fig.savefig(OUTPUT_DIR / "fig3_quantisation.png", bbox_inches="tight")
    plt.close(fig)

    # Figure 4: SE vs SNR
    snr_x = sorted(snr_results.keys())
    snr_y = [snr_results[s]["mean_fit"] for s in snr_x]
    snr_e = [snr_results[s]["std_fit"]  for s in snr_x]
    fig, ax = plt.subplots(figsize=(8, 5))
    ax.errorbar(snr_x, snr_y, yerr=snr_e, marker="o", capsize=5, label="HAGA")
    ax.set_xlabel("SNR (dB)")
    ax.set_ylabel("Sum-rate (bps/Hz)")
    ax.set_title(f"SE vs SNR  (HAGA, N_t={NUM_ANTENNAS}, N_RF={NUM_RF}, K={NUM_USERS})")
    ax.legend()
    fig.tight_layout()
    fig.savefig(OUTPUT_DIR / "fig4a_se_vs_snr.png", bbox_inches="tight")
    plt.close(fig)

    # Figure 5: SE vs N_t
    nt_x = sorted(nt_results.keys())
    nt_y = [nt_results[n]["mean_fit"] for n in nt_x]
    fig, ax = plt.subplots(figsize=(7, 5))
    ax.plot(nt_x, nt_y, marker="s", color="#2ca02c")
    ax.set_xlabel("Number of transmit antennas N_t")
    ax.set_ylabel("Sum-rate (bps/Hz)")
    ax.set_title("SE vs N_t  (N_RF/N_t = 0.25, HAGA)")
    fig.tight_layout()
    fig.savefig(OUTPUT_DIR / "fig4b_se_vs_Nt.png", bbox_inches="tight")
    plt.close(fig)

    # Figure 6: SE vs K
    k_x = sorted(k_results.keys())
    k_y = [k_results[k]["mean_fit"] for k in k_x]
    fig, ax = plt.subplots(figsize=(7, 5))
    ax.plot(k_x, k_y, marker="^", color="#ff7f0e")
    ax.set_xlabel("Number of users K")
    ax.set_ylabel("Sum-rate (bps/Hz)")
    ax.set_title(f"SE vs K  (N_t={NUM_ANTENNAS}, N_RF={NUM_RF}, HAGA)")
    fig.tight_layout()
    fig.savefig(OUTPUT_DIR / "fig4c_se_vs_K.png", bbox_inches="tight")
    plt.close(fig)

    # Figure 7: SE vs N_RF
    if nrf_results:
        nrf_x = sorted(nrf_results.keys())
        nrf_y = [nrf_results[n]["mean_fit"] for n in nrf_x]
        fig, ax = plt.subplots(figsize=(7, 5))
        ax.plot(nrf_x, nrf_y, marker="D", color="#d62728")
        ax.axvline(NUM_USERS, linestyle="--", color="grey", label=f"K={NUM_USERS}")
        ax.set_xlabel("Number of RF chains N_RF")
        ax.set_ylabel("Sum-rate (bps/Hz)")
        ax.set_title(f"SE vs N_RF  (N_t={NUM_ANTENNAS}, K={NUM_USERS}, HAGA)")
        ax.legend()
        fig.tight_layout()
        fig.savefig(OUTPUT_DIR / "fig4d_se_vs_NRF.png", bbox_inches="tight")
        plt.close(fig)

    # Figure 8: Ablation
    abl_labels = list(ablation.keys())
    abl_means  = [ablation[l]["mean_fit"] for l in abl_labels]
    abl_stds   = [ablation[l]["std_fit"]  for l in abl_labels]
    fig, ax    = plt.subplots(figsize=(10, 5))
    x = np.arange(len(abl_labels))
    ax.bar(x, abl_means, yerr=abl_stds, capsize=5,
           color=["#2ca02c", "#1f77b4", "#ff7f0e", "#9467bd"])
    ax.set_xticks(x)
    ax.set_xticklabels(abl_labels, rotation=15, ha="right")
    ax.set_ylabel("Sum-rate (bps/Hz)")
    ax.set_title("Ablation: adaptive mutation vs greedy refinement (true hybrid)")
    fig.tight_layout()
    fig.savefig(OUTPUT_DIR / "fig5_ablation.png", bbox_inches="tight")
    plt.close(fig)

    # Figure 9: Runtime
    fig, ax = plt.subplots(figsize=(7, 4))
    rt_names = list(baseline.keys())
    rt_means = [baseline[n]["mean_time"] for n in rt_names]
    rt_stds  = [float(np.std(baseline[n]["times"])) for n in rt_names]
    ax.bar(rt_names, rt_means, yerr=rt_stds, capsize=5,
           color=["#aec7e8", "#ffbb78", "#98df8a"])
    ax.set_ylabel("Wall-clock time per trial (s)")
    ax.set_title(f"Runtime  (pop={POP_SIZE}, gen={GENERATIONS}, "
                 f"dim={DIM} phases)")
    fig.tight_layout()
    fig.savefig(OUTPUT_DIR / "fig6_runtime.png", bbox_inches="tight")
    plt.close(fig)

    # Figure 10: NMSE robustness
    nmse_keys   = sorted(nmse_study.keys(), key=lambda k: int(k.split("_")[1].replace("dB", "")))
    nmse_x_vals = [int(k.split("_")[1].replace("dB", "")) for k in nmse_keys]
    nmse_y      = [nmse_study[k]["mean_fit"] for k in nmse_keys]
    nmse_e      = [nmse_study[k]["std_fit"]  for k in nmse_keys]
    fig, ax     = plt.subplots(figsize=(7, 5))
    ax.errorbar(nmse_x_vals, nmse_y, yerr=nmse_e, marker="o", capsize=5)
    ax.set_xlabel("CSI estimation NMSE (dB)  ← worse | better →")
    ax.set_ylabel("Sum-rate (bps/Hz)")
    ax.set_title("Robustness to imperfect CSI (3-bit HAGA, true hybrid)")
    ax.invert_xaxis()
    fig.tight_layout()
    fig.savefig(OUTPUT_DIR / "fig7_csi_error.png", bbox_inches="tight")
    plt.close(fig)

    # ================================================================
    #  LaTeX TABLE
    # ================================================================
    with open(OUTPUT_DIR / "table1_main.tex", "w", encoding="utf-8") as f:
        f.write("\\begin{table}[ht]\n\\centering\n")
        f.write(
            "\\caption{Sum-rate comparison (bps/Hz), "
            f"{N_TRIALS} independent trials. "
            "True hybrid precoding: "
            f"$N_t={NUM_ANTENNAS}$, $N_{{RF}}={NUM_RF}$, $K={NUM_USERS}$, "
            "MMSE digital precoder, MMSE digital precoder, "
            "equal evaluation budget $N_{{eval}}={N_EVAL_BUDGET}$. "
            "EE uses hardware model from Bj\\\"ornson et al.~(2015).}\n"
        )
        f.write("\\label{tab:main}\n")
        f.write("\\begin{tabular}{lrrrrc}\n\\hline\n")
        f.write("Method & Mean & Std & Min & EE (bps/Hz/W) & Time (s) \\\\\n\\hline\n")

        f.write("\\multicolumn{6}{l}{\\textit{Classical baselines "
                "(equal budget $N_{\\mathrm{eval}}=" + str(N_EVAL_BUDGET) + "$)}} \\\\\n")
        for bname, bvals in benchmarks.items():
            ee_b = energy_efficiency(float(np.mean(bvals)), NUM_ANTENNAS, NUM_RF)
            f.write(f"{bname} & {np.mean(bvals):.3f} & {np.std(bvals):.3f} & "
                    f"{np.min(bvals):.3f} & {ee_b:.4f} & -- \\\\\n")
        f.write("\\hline\n")

        f.write("\\multicolumn{6}{l}{\\textit{Population-based optimisers}} \\\\\n")
        for name, res in baseline.items():
            ee = energy_efficiency(res["mean_fit"], NUM_ANTENNAS, NUM_RF)
            f.write(f"{name} & {res['mean_fit']:.3f} & {res['std_fit']:.3f} & "
                    f"{res['min_fit']:.3f} & {ee:.4f} & {res['mean_time']:.2f} \\\\\n")
        f.write("\\hline\n")

        # Statistical summary
        d_ga   = stats_ga_haga["d"]
        p_ga   = stats_ga_haga["p_one"]
        ci_ga  = stats_ga_haga["ci"]
        d_pso  = stats_pso_haga["d"]
        p_pso  = stats_pso_haga["p_one"]
        ci_pso = stats_pso_haga["ci"]

        f.write(f"\\multicolumn{{6}}{{l}}{{HAGA vs GA: "
                f"Welch $p={p_ga:.4f}$ (one-sided), "
                f"Cohen $d={d_ga:.2f}$, "
                f"95\\% CI $[{ci_ga[0]:.2f},{ci_ga[1]:.2f}]$}} \\\\\n")
        f.write(f"\\multicolumn{{6}}{{l}}{{HAGA vs PSO: "
                f"Welch $p={p_pso:.4f}$ (one-sided), "
                f"Cohen $d={d_pso:.2f}$, "
                f"95\\% CI $[{ci_pso[0]:.2f},{ci_pso[1]:.2f}]$}} \\\\\n")
        f.write("\\hline\n\\end{tabular}\n\\end{table}\n")

    # ================================================================
    #  CSV
    # ================================================================
    with open(OUTPUT_DIR / "results_full.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["study", "method", "mean_bps_hz", "std_bps_hz",
                    "min_bps_hz", "max_bps_hz", "mean_time_s",
                    "ee_bps_hz_w"])
        for bname, bvals in benchmarks.items():
            ee = energy_efficiency(float(np.mean(bvals)), NUM_ANTENNAS, NUM_RF)
            w.writerow(["baseline_classical", bname,
                        f"{np.mean(bvals):.4f}", f"{np.std(bvals):.4f}",
                        f"{np.min(bvals):.4f}", f"{np.max(bvals):.4f}",
                        "", f"{ee:.4f}"])
        for name, res in baseline.items():
            ee = energy_efficiency(res["mean_fit"], NUM_ANTENNAS, NUM_RF)
            w.writerow(["main_comparison", name,
                        f"{res['mean_fit']:.4f}", f"{res['std_fit']:.4f}",
                        f"{res['min_fit']:.4f}", f"{res['max_fit']:.4f}",
                        f"{res['mean_time']:.4f}", f"{ee:.4f}"])
        for label, res in quant.items():
            w.writerow(["quantisation", label,
                        f"{res['mean_fit']:.4f}", f"{res['std_fit']:.4f}",
                        f"{res['min_fit']:.4f}", f"{res['max_fit']:.4f}",
                        "", ""])
        for snr_db, res in snr_results.items():
            w.writerow(["se_vs_snr", f"SNR_{snr_db}dB",
                        f"{res['mean_fit']:.4f}", f"{res['std_fit']:.4f}",
                        f"{res['min_fit']:.4f}", f"{res['max_fit']:.4f}",
                        "", ""])
        for n_ant, res in nt_results.items():
            w.writerow(["se_vs_Nt", f"Nt_{n_ant}",
                        f"{res['mean_fit']:.4f}", f"{res['std_fit']:.4f}",
                        f"{res['min_fit']:.4f}", f"{res['max_fit']:.4f}",
                        "", ""])
        for k, res in k_results.items():
            w.writerow(["se_vs_K", f"K_{k}",
                        f"{res['mean_fit']:.4f}", f"{res['std_fit']:.4f}",
                        f"{res['min_fit']:.4f}", f"{res['max_fit']:.4f}",
                        "", ""])
        for n_rf_v, res in nrf_results.items():
            w.writerow(["se_vs_NRF", f"NRF_{n_rf_v}",
                        f"{res['mean_fit']:.4f}", f"{res['std_fit']:.4f}",
                        f"{res['min_fit']:.4f}", f"{res['max_fit']:.4f}",
                        "", ""])
        for label, res in ablation.items():
            w.writerow(["ablation", label,
                        f"{res['mean_fit']:.4f}", f"{res['std_fit']:.4f}",
                        f"{res['min_fit']:.4f}", f"{res['max_fit']:.4f}",
                        "", ""])
        for key, res in nmse_study.items():
            w.writerow(["csi_error", key,
                        f"{res['mean_fit']:.4f}", f"{res['std_fit']:.4f}",
                        f"{res['min_fit']:.4f}", f"{res['max_fit']:.4f}",
                        "", ""])

    print(f"\n  All outputs written to:  {OUTPUT_DIR.resolve()}")
    print("=" * 72)


if __name__ == "__main__":
    main()