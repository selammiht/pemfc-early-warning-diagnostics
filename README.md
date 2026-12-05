# Fuel Cell Early Warning Diagnostics

This project is a small diagnostic tool for PEM fuel cell stacks.

The practical problem is simple: stack voltage falls slowly as a cell ages, but operators also see noise, missing sensor values, and normal variation between stacks. If an alarm is too sensitive, workshops get false stops. If it is too late, the stack is already in poor condition.

The code takes multivariate sensor time series, cleans it, builds a healthy baseline from early operation, and compares three ways of raising an early warning:

1. A statistical voltage limit (3-sigma control limit)
2. PCA reconstruction error, which flags when sensors stop moving together
3. Isolation Forest, a data-driven anomaly detector

Training and testing are split by stack, not by shuffling rows, so the models are not tested on the same units they were fitted on.

## Who it is for

Reliability and test engineers who need to inspect a stack’s voltage trend, see when an alarm would have fired, and compare a simple rule against a multivariate method.

![Dashboard Preview](assets/dashboard.png)

---

## How to run it

```bash
python -m venv .venv
.venv\Scripts\Activate.ps1
pip install -r requirements.txt
python -m src.ingest
python -m src.preprocessing
python run_benchmark.py
streamlit run app.py