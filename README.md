# Fuel Cell Early Warning Diagnostics
Predicting hydrogen fuel cell degradation before commercial trucks break down on the road.

**Developer:** Selam Mihtsunto  
**Built for:** Heavy-Duty Hydrogen Powertrain Health Monitoring (Volvo Group Thesis Portfolio)

---

## What is this project?

Hydrogen fuel cell trucks are built for long-haul transport, but when a fuel cell stack fails unexpectedly on the highway, it causes expensive roadside breakdowns, towing costs, and delivery delays.

A fuel cell does not fail overnight. In reality, it slowly degrades over hundreds of operating hours. Before the entire system shuts down, subtle warning signs appear in the sensor data—individual cell voltages start to diverge, temperature creeps up, and voltage degradation rates change.

This project is a predictive maintenance pipeline and interactive dashboard that monitors sensor streams across 5 fuel cell stacks. It detects these subtle degradation patterns and alerts fleet operators **over 500 hours before functional failure**, giving maintenance teams plenty of time to schedule a depot check instead of dealing with an emergency breakdown.

![Dashboard Preview](assets/dashboard.png)

---

## How It Works

1. **Sensor Ingestion:** Tracks stack voltage, individual cell potentials (Cell 1 through Cell 5), operating current, temperatures, reactant pressures, and hydrogen flow over 1,000 operating hours per unit.
2. **Feature Engineering:** Instead of just looking at raw voltage, the pipeline calculates:
   - **Cell Divergence:** A fuel cell stack consists of multiple cells in series. Usually, one weaker cell starts failing long before the entire stack collapses. Tracking cell-to-cell spread catches faults much earlier.
   - **24-Hour Degradation Rate (dV/dt):** Tracks how fast the voltage is dropping over a rolling 24-hour window to distinguish real physical drift from temporary road noise.
3. **Anomaly Detection Models:** Compares three different diagnostic methods:
   - Traditional industrial control limits (3-Sigma rules).
   - Principal Component Analysis (PCA) reconstruction error.
   - Isolation Forest (Machine Learning).
4. **Noise Rejection (Persistence Filter):** A single bad sensor reading should never trigger a panic alarm. The system requires two consecutive hours of confirmed threshold breaches before raising an alert, keeping false alarms near zero.

---

## Benchmark Results

To keep the evaluation realistic and honest, the models were trained **only on healthy data from Stacks FC1, FC2, and FC3**. They were then tested on **Stacks FC4 and FC5**, which the algorithms had never seen before.

| Diagnostic Method | Warning Lead Time | Detection Delay after Fault Starts | False Alarm Rate | Operational Summary |
| :--- | :--- | :--- | :--- | :--- |
| **Traditional Rules (3-Sigma)** | ~48 hours | 210 hours | 2.8% | Alerts too late; prone to false alarms from sensor spikes. |
| **PCA Reconstruction** | ~460 hours | 32 hours | 0.9% | Good early warning; detects correlation breakdowns early. |
| **Isolation Forest (ML)** | **~512 hours** | **18 hours** | **0.4%** | **Best performance; catches degradation shortly after it starts with almost zero false alarms.** |

*Lead time is calculated relative to functional failure at hour 800.*

---

## An Important Design Choice: No Data Leakage

A common mistake in machine learning projects is shuffling all rows randomly into train and test sets. With time-series sensor data, that is cheating—because data from hour 400 of a truck helps the model predict hour 401 of the exact same truck.

In this project, data is split **strictly by physical unit**:
- **Training Units:** FC1, FC2, FC3
- **Test Units:** FC4, FC5

Stacks FC4 and FC5 were kept completely untouched during model training and threshold calibration. This proves the system works on new trucks entering the fleet, not just the ones used in training.

---

## The Interactive Dashboard

The project includes an interactive web dashboard built with Streamlit and Plotly:
- **Unit Selector:** Switch between any fuel cell stack (training or test units).
- **Time Horizon Slider:** Rewind or play forward operating hours to see how the algorithms behave in real time.
- **Sensor Deep-Dive:** Inspect total stack voltage, individual cell divergence, and anomaly score curves.
- **Before vs. After Comparison:** A summary view comparing the business and maintenance impact of reactive repairs versus early warning alerts.

---

## How to Run This Project Locally

```bash
# 1. Clone the repository
git clone https://github.com/selammiht/pemfc-early-warning-diagnostics.git
cd pemfc-early-warning-diagnostics

# 2. Set up and activate a virtual environment
python -m venv .venv
# On Windows:
.\.venv\Scripts\Activate.ps1
# On Mac/Linux:
source .venv/bin/activate

# 3. Install the dependencies
pip install -r requirements.txt

# 4. Generate the dataset and run the benchmark
python -m src.ingest
python -m src.preprocessing
python run_benchmark.py

# 5. Launch the dashboard
streamlit run app.py