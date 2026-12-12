# Household Electric Power Consumption Forecasting (Multi-Step GRU)

Final project for the **Multi-Agent Learning** course — Master's in Software Engineering, University of Craiova.

- **Author:** Bouveanu Petrișor
- **Instructors:** Prof. Costin Bădică, Lect. Alexandru Becheru

## Problem Statement

Short-term forecasting of residential electricity demand (`Global_active_power`, in kW) using multivariate recurrent neural networks. Starting from the LSTM baseline by Jason Brownlee (*"How to Develop LSTM Models for Time Series Forecasting"*, 2018), this project targets three extensions:

1. Direct **24-hour multi-step forecasting** from a 72-hour historical lookback window.
2. Integration of **causal rolling-window statistics** (6h, 24h mean and standard deviation) and cyclical calendar features (`sin`/`cos` encodings).
3. Leakage-free chronological evaluation using **RMSE**, **MAE**, and **Seasonal MASE** ($m = 24$, Hyndman & Koehler, 2006).

## Dataset

- **Source:** UCI Machine Learning Repository — *Individual Household Electric Power Consumption* (DOI: `10.24432/C58K54`)
- **Direct archive:** `https://archive.ics.uci.edu/static/public/235/individual+household+electric+power+consumption.zip`
- **Resolution:** ~2.07M minute-level measurements (Dec 2006 – Nov 2010), aggregated to hourly averages.

## Planned Structure

to be completed