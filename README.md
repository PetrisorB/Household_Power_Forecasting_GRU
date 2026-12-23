# Household Electric Power Consumption Forecasting (Multi-Step GRU)

Final project for the **Multi-Agent Learning** course — Master's in Software Engineering, University of Craiova.

- **Author:** Bouveanu Petrișor
- **Instructors:** Prof. Costin Bădică, Lect. Alexandru Becheru
- **Repository:** [github.com/PetrisorB/Household_Power_Forecasting_GRU](https://github.com/PetrisorB/Household_Power_Forecasting_GRU)

## Problem Statement

Short-term forecasting of residential electricity demand (`Global_active_power`, in kW) using multivariate recurrent neural networks. Starting from the LSTM baseline by Jason Brownlee (*"How to Develop LSTM Models for Time Series Forecasting"*, 2018), this project implements three core extensions:

1. **Direct 24-hour multi-step forecasting** (`72h` lookback $\rightarrow$ `24h` simultaneous output via `Dense(24)`), avoiding recursive error drift.
2. **Causal rolling-window statistics** (backward-looking 6h and 24h mean and standard deviation) paired with **cyclical calendar encodings** (`hour_sin`, `hour_cos`, `dow_sin`, `dow_cos`).
3. **Leakage-free chronological evaluation** (70% / 15% / 15% split) using physical-unit **RMSE**, **MAE**, and **Seasonal MASE** ($m = 24$, Hyndman & Koehler, 2006).

## Dataset

- **Source:** UCI Machine Learning Repository — *Individual Household Electric Power Consumption* (DOI: `10.24432/C58K54`)
- **Direct archive:** `https://archive.ics.uci.edu/static/public/235/individual+household+electric+power+consumption.zip`
- **Resolution & Preprocessing:** 2,075,259 minute-level measurements (Dec 2006 – Nov 2010) resampled to **34,589 hourly averages**. The 421 completely missing hours are filled strictly causally using iterative weekly seasonal lags (`shift(168)`, up to 4 weeks back) with a 24h fallback, preserving zero future leakage.
- **Splits (`72h -> 24h` windows):** 24,101 Train / 5,090 Validation / 5,090 Test windows. All `MinMaxScaler` instances and the Seasonal MASE denominator (`0.661769 kW`) are fitted exclusively on the training partition.

## Repository Structure

```text
Household_Power_Forecasting_GRU/
├── documentation/
│   ├── Household_Power_Forecasting_GRU_Presentation.pptx   	# 15-minute oral presentation slides
│   ├── Household_Power_Forecasting_GRU_Techincal_Report.pdf  	# Final technical report (PDF)
│   └── raport.docx                                         	# Technical report source (DOCX)
├── figures/
│   ├── fig1_eda_seasonality.png                            	# Chronological splits & diurnal profile
│   ├── fig2_training_curves.png                            	# Train vs. Val MSE & EarlyStopping
│   ├── fig3_ablation_comparison.png                        	# M1–M5 RMSE/MAE & Pareto frontier
│   ├── fig4_horizon_error_evolution.png                    	# Lead-time RMSE & MASE (t+1h..t+24h)
│   ├── fig5_forecast_examples_24h.png                      	# Qualitative 24h forecast examples
│   └── fig6_error_analysis_by_hour.png                     	# Hourly MAE & residual distribution
├── notebooks/
│   └── Household_Power_Forecasting_GRU.ipynb               	# End-to-end Google Colab notebook (T4 GPU)
├── results/
│   ├── test_results_summary.csv                            	# Consolidated M1–M5 test benchmark table
│   └── horizon_rmse_checkpoints.csv                        	# Lead-time RMSE checkpoints (t+1h..t+24h)
├── src/
│   ├── __init__.py
│   ├── data_loader.py                                      	# Automated UCI download, hourly resample & causal 168h fill
│   ├── features.py                                         	# Causal 6h/24h rolling stats, sin/cos encodings & splits
│   ├── metrics.py                                          	# Inverse scaling, RMSE, MAE & Seasonal MASE (m=24)
│   ├── models.py                                           	# Seasonal Naive, LSTM baseline, 1L GRU & 2L Stacked GRU
│   └── train.py                                            	# Reproducible M1–M5 ablation runner (SEED=42) & CSV export
├── .gitignore
├── README.md
└── requirements.txt
```

*(Note: Raw UCI files in `data/` and trained `.keras` checkpoints in `artifacts/` are excluded via `.gitignore` and regenerated automatically when running the pipeline.)*

## Experimental Results (5,090 Unseen 24h Test Windows)

### Overall Ablation Benchmark

| Model | Features | Params | Epochs | Train Time (s) | RMSE (kW) | MAE (kW) | MASE ($m=24$) | RMSE Gain vs. Naive |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| M1: Seasonal Naive (24h) | 1 (Target lag 24h) | 0 | 0 | 0.00 | 0.7448 | 0.4977 | 0.7521 | 0.00% |
| M2: LSTM Multi-Step (1L, 64) | 7 (Base) | 19,992 | 19 | 40.07 | 0.5971 | 0.4435 | 0.6701 | +19.83% |
| M3: GRU Simple (1L, 64) | 7 (Base) | 15,576 | 22 | 43.34 | 0.5928 | 0.4467 | 0.6750 | +20.41% |
| **M4: GRU (1L, 64) + Rolling** | **15 (Base + Rolling + Cyclical)** | **17,112** | **37** | **70.76** | **0.5828** | **0.4255** | **0.6430** | **+21.75%** |
| M5: GRU Stacked (2L, 64->32) + Rolling | 15 (Base + Rolling + Cyclical) | 25,752 | 20 | 53.79 | 0.5821 | 0.4356 | 0.6582 | +21.84% |

### Multi-Step Horizon RMSE Checkpoints (kW)

| Model | `t+1h` | `t+6h` | `t+12h` | `t+18h` | `t+24h` |
| :--- | ---: | ---: | ---: | ---: | ---: |
| M1: Seasonal Naive (24h) | 0.7454 | 0.7448 | 0.7448 | 0.7446 | 0.7447 |
| M2: LSTM Multi-Step (1L, 64) | 0.5032 | 0.6016 | 0.6009 | 0.6065 | 0.6043 |
| M3: GRU Simple (1L, 64) | 0.4883 | 0.5993 | 0.6004 | 0.6030 | 0.5943 |
| **M4: GRU (1L, 64) + Rolling** | **0.4858** | **0.5894** | **0.5884** | **0.5914** | **0.5833** |
| M5: GRU Stacked (2L, 64->32) + Rolling | 0.4936 | 0.5836 | 0.5912 | 0.5903 | 0.5804 |

### Key Takeaways

- **GRU vs. LSTM parsimony (`M2` $\rightarrow$ `M3`):** Switching from LSTM to GRU on the exact same 7 base features reduces trainable parameters by **22.1%** (19,992 $\rightarrow$ 15,576) while lowering test RMSE (`0.5971` $\rightarrow$ `0.5928 kW`).
- **Feature engineering drives the largest gain (`M3` $\rightarrow$ `M4`):** Adding causal 6h/24h rolling statistics and cyclical encodings adds only 1,536 parameters yet reduces MAE by **4.75%** (`0.4467` $\rightarrow$ `0.4255 kW`) and achieves the best **Seasonal MASE (`0.6430`)**.
- **Pareto optimality (`M4` vs. `M5`):** Stacking a second GRU layer increases parameter count by **50.5%** (to 25,752) for a negligible `0.0007 kW` RMSE shift while degrading MAE (`0.4356 kW`) and MASE (`0.6582`) due to earlier validation-loss saturation (EarlyStopping at epoch 20 vs. 37).

![Ablation Comparison](figures/fig3_ablation_comparison.png)

## How to Reproduce

### Option 1: Google Colab (Recommended — T4 GPU, ~3.5 min total training)

1. Open `notebooks/Household_Power_Forecasting_GRU.ipynb` in [Google Colab](https://colab.research.google.com/).
2. Select **Runtime $\rightarrow$ Change runtime type $\rightarrow$ T4 GPU**.
3. Run **Runtime $\rightarrow$ Run all** to automatically download the UCI dataset, train M1–M5 with `SEED = 42`, export CSV tables, and regenerate all six 300 DPI evaluation plots.

### Option 2: Local Execution (Python 3.10+)

```bash
git clone [https://github.com/PetrisorB/Household_Power_Forecasting_GRU.git](https://github.com/PetrisorB/Household_Power_Forecasting_GRU.git)
cd Household_Power_Forecasting_GRU

python -m venv .venv
# Windows PowerShell:
.venv\Scripts\Activate.ps1
# Linux / macOS:
# source .venv/bin/activate

pip install -r requirements.txt
```

Run individual pipeline verification steps from the repository root:

```bash
python -m src.data_loader   # Download UCI archive, resample hourly & verify 0 NaNs
python -m src.features      # Build 72h->24h windows & verify MASE scale (0.661769 kW)
```

Run the full M1–M5 ablation training suite and regenerate `results/*.csv`:

```bash
python -m src.train
```