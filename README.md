# syncrom

`syncrom` is a lightweight Python library (NumPy and SciPy only) and reproducibility suite for partially identified reduced-order synchronous grid models, exact discrete Wirtinger adjoint forecastability, convex minimax optimal experimental design (OED), and cross-grid conformal contingency screening.

## Installation

Install the core library in editable mode from this repository:

```bash
pip install -e .
```

Optional extras install development tests or full grid-simulation dependencies used by `repro/`:

```bash
pip install -e ".[dev]"
pip install -e ".[repro]"
```

## Library Modules

All public symbols are exported at the top level of `syncrom`:

- `syncrom.kron`: Center-of-inertia (COI) metrics, bus-admittance construction (`build_ybus`), Schur-complement Kron reduction (`build_kron`, `kron_eval`), exact salient-pole coupling (`kron_eval_salient`), and the differential power topology-consistency gate (`differential_topology_residual`).
- `syncrom.identification`: Minimax harmonic decay rate (`harmonic_minimax_rate`), Hann weak-form swing identification (`identify_swing_single`, `identify_device_weak`), damping-corrected droop fitting (`fit_pe_droop`), two-state raw/quotient/MAP/soft-MAP/EB q-axis closures, and the high-level `QuotientClosureModel` wrapper.
- `syncrom.rollout`: Vectorized Heun time-domain simulator (`rollout_batch`) supporting isotropic and salient-pole Kron coupling, line trips, and bus faults.
- `syncrom.adjoint`: Exact discrete reverse-mode Wirtinger adjoints (`adjoint_grad_heun`), tangent forward JVPs (`jvp_heun_on_tape`), plain Hutchinson (`adjoint_hutchinson_heun`), and deflated JVP Hutch++ (`adjoint_hutchpp_heun`).
- `syncrom.oed`: Parameter Jacobians (`jac_y_3param`, `jac_y_4param`), linearized MAP posterior covariance (`posterior_covariance`), directional noise gains (`gamma_from_jacs`), and convex minimax event selection with Frank-Wolfe dual lower bounds and one-swap Fedorov exchange (`solve_convex_minimax_oed`).
- `syncrom.conformal`: Finite-sample split-conformal quantiles (`conformal_quantile`, `split_conformal_stats`, `split_conformal_cal_beta`), zero-shot transfer (`zero_shot_transfer`), pure-SciPy covariate-shift weighting (`weighted_conformal_transfer`), and online adaptive conformal inference (`adaptive_conformal_inference`).
- `syncrom.pmu`: PMU noise injection (`add_pmu_noise`), causal complementary angle filtering (`eval_angle_filter_event`), and IEEE C37.118.1a M-class FIR filtering (`apply_mclass_pmu_filter`, `eval_angle_filter_mclass`).
- `syncrom.ibr`: Generic grid-following reactive-current fault ride-through (`identify_frt`, `frt_forward`) and grid-forming reactive-priority circular current limiting (`reconstruct_emf`, `universal_fault_current`, `fault_envelope`).

## Quickstart

Run the self-contained 3-machine synthetic example:

```bash
python examples/quickstart_screening.py
```

Minimal API example:

```python
import numpy as np
from syncrom import QuotientClosureModel, harmonic_minimax_rate, sim_qaxis_2s

mu0, t_do0 = harmonic_minimax_rate(3.0, 12.0)  # 0.2083 s^-1, 4.80 s
dt = 0.01
t = np.arange(300) * dt
d_vt = -0.08 * np.exp(-0.8 * t)[:, None]
d_id = 0.05 * np.sin(2.5 * t)[:, None]
d_eq = sim_qaxis_2s(8.0, 0.4, 40.0, 0.4, dt, d_vt[:, 0], d_id[:, 0])[:, None]

model = QuotientClosureModel(t_do_fixed=t_do0, mode="map").fit([(dt, d_vt, d_id, d_eq)])
pred = model.predict(dt, d_vt[:, 0], d_id[:, 0], machine_idx=0)
```

## Testing

The unit test suite requires only `numpy`, `scipy`, and `pytest` (no external grid simulator):

```bash
python -m pytest -q
```

## Reproducibility Suite (`repro/`)

The `repro/` directory contains the experiment runners, locked JSON reference outputs (`results_*.json`), SHA-256 hash manifest (`data_hashes.json`), and plotting scripts used to generate the benchmark results. Large simulation caches (`*.pkl`, `*.npz`) are excluded from version control. With `andes` installed (`pip install -e ".[repro]"`), execute inside `repro/`:

1. `python generate_datasets.py` — generate IEEE 39, NPCC 140, and WECC 179 event caches.
2. `python run_synchronous_suite.py` — run core quotient closure and triad ablation benchmarks.
3. `python run_forecastability_oed.py` — run adjoint parity, Hutch++, and convex minimax OED benchmarks.
4. `python run_conformal.py` — run event-level conformal bands, zero-shot transfer, and online ACI.
5. `python run_wecc_validation.py` — run isotropic and salient-pole WECC validation.
6. `python run_baselines.py` — run nameplate, EKF, EDMD, and compositional neural closure baselines.
7. `python run_stress_tests.py` — run ZIP/P load, saliency, bolted-fault, topology-gate, and M-class FIR tests.
8. `python run_gesl_and_appendix.py` — run field PMU checks and inverter fault-primitive scripts.

Field recordings used in `run_gesl_and_appendix.py` come from the public Oak Ridge National Laboratory Grid Event Signature Library (GESL) and the IEEE DataPort HIL PMU dataset.

## License

MIT License. See [LICENSE](LICENSE).

## Citation

See [CITATION.cff](CITATION.cff) for software citation metadata.
