# Figure reproduction

Run each script with `--out DIR` from the repository root using the core environment. Figure 1 repairs the submitted bitmap. The statistical figures read drug-level or aggregate tables. Figures S2 and S3 export vector PDF 1.4 with embedded fonts and 600 dpi PNG.

| Figure | Renderer or published location | Inputs |
|---|---|---|
| 1 | `repair_figure1.py` | `data/Figure1.png`. Supply Segoe UI Regular via `--font FILE` on systems without the font. |
| 2 | `draw_figure2.py` | `data/panel_2*.csv`, two-stage architecture, distributions and comparator results. |
| 3 | Retained manuscript Fig. 3 | Original development model benchmarking and feature selection; Tables S1/S2 and analysis 07. |
| 4 | `draw_figure4.py` | `data/Figure4*.csv` from the source-data archive, including permutation and SHAP dependence panels. |
| 5 | `draw_figure5.py` | `data/Figure5*.csv` and analysis 05 EM predictions, review estimates and calibration definitions. |
| 6 | Retained manuscript Fig. 6 | Locked target queue and comparator rankings. `reproduce.py` recalculates yields and exports the queue exchange. |
| 7 | `draw_figure7.py` | `data/Figure7_*.csv` and the source summary for global and local SHAP. |
| 8 | `draw_figure8.py` | `data/panel_8*.csv` and analysis 05 external estimates and paired differences. |
| S1 | Retained Supplementary Fig. S1 in Additional file 1 | Target calibration and cross-fitted adjustment; related results in Table S3 and analysis 05. |
| S2 | `draw_figure_s2.py` | Analysis 08 paired RPS, Murphy terms, burst groups, drug-level SHAP and tests. |
| S3 | `draw_figure_s3.py` | Analyses 09 and 10 common-cohort metrics, severity correlations, strata, regressions and individual permutation draws. |

```powershell
.\.venv\Scripts\python.exe -B revision_r1\figures\draw_figure_s2.py --out run-r1-check-s2
.\.venv\Scripts\python.exe -B revision_r1\figures\draw_figure_s3.py --out run-r1-check-s3
```

The release verifier renders both supplementary figures into its own figures subdirectory and checks PDF structure and PNG resolution.
