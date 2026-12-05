# Switch & Listen (IEEE I2MTC 2027)

Reproducible analysis code, pre-computed CSV outputs, figures, LaTeX manuscript sources, and pre-registration documents for:

> **Abdullah Hamza Cengil**, *"Switch & Listen: Measuring Grid Impedance and Inverter Admittance Separately from Field Recordings of a Photovoltaic Plant,"* submitted to IEEE I2MTC 2027.

## Repository Structure

| Path | Description |
|---|---|
| `src/` | Complete Python analysis pipeline computing every number, table, and figure from the raw field recordings. |
| `results/` | Pre-computed numerical outputs (CSV/JSON/NPZ) from the public September 2024 KIT dataset. *(Pre-computed CSVs derived from KIT's pre-publication injection record `10.5281/zenodo.23761404` are intentionally omitted until that Zenodo record is public; run `python src/kit_reference.py` once published.)* |
| `preregistrations/` | English summary (`INDEX.md`) of every pre-registered rule set, decision threshold, commit timestamp, and outcome. *(Dated local archive available upon request.)* |
| `paper/` | IEEEtran LaTeX manuscript (`main.tex`), auto-generated macro definitions (`numbers.tex`), and tables (`tab_budget.tex`, `tab_robustness.tex`, `tab_tests.tex`). |
| `figures/` | Publication vector PDF figures (`fig0_model.pdf`, `fig1_relay_close.pdf`, `fig3_z_y.pdf`, `fig4_prediction.pdf`). |

## Raw Data

The raw field recordings are **not** redistributed here and are publicly available under CC BY 4.0 from KIT on Zenodo:

- **Main switching dataset (September 2024):** E. Förstner *et al.*, Zenodo, Mar. 2026, DOI: [10.5281/zenodo.16306034](https://doi.org/10.5281/zenodo.16306034).
- **Injection reference dataset (December 2024):** E. Förstner *et al.*, Zenodo, 2026, DOI: [10.5281/zenodo.23761404](https://doi.org/10.5281/zenodo.23761404).

Place downloaded raw files under `data/raw/` (and injection files under `data/kit_reference/raw/`).

## Environment & Reproduction

```bash
python -m venv .venv
source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

Full reproduction order from raw Zenodo files:
1. `python src/compute_phasors.py` (and `--window hann` for Type B Hann sensitivity)
2. `python src/analysis_switching.py`
3. `python src/source_frame.py`
4. `python src/passive_window.py`
5. `python src/analysis_notch.py`
6. `python src/robustness.py`
7. `python src/baseline_voltage_fit.py`
8. `python src/site_requirements.py`
9. `python src/prediction_band.py`
10. `python src/uncertainty_budget.py`
11. `python src/n_test.py`
12. `python src/check_zero_sequence.py`
13. `python src/sun_switch.py`
14. `python src/power_step.py`
15. `python src/gp_identification.py`
16. `python src/posthoc_checks.py`
17. `python src/kit_reference.py`
18. `python src/plant_state_ml.py --run`
19. `python src/plant_state_posthoc.py`
20. `python src/plant_state_fingerprint.py`
21. `python src/plant_power_ml.py --run`
22. `python src/figures.py`
23. `python src/paper_numbers.py`

## Compiling the Paper

Compile `paper/main.tex` using `pdflatex`, `xelatex`, or `tectonic` (ensure `figures/*.pdf` are accessible via `../figures/`).

## License

Code is released under the MIT License (`LICENSE`). Third-party datasets retain their original Zenodo licenses (CC BY 4.0).
