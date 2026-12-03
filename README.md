# 🏎️ Formula 1 Telemetry & Race Strategy Dashboard

A fast, mobile-responsive Formula 1 telemetry, tire degradation, and race strategy analytics web application built with **Streamlit**, **Plotly**, **FastF1**, and **OpenF1**.

Designed with a broadcast-inspired dark interface, columnar Parquet caching, and tab-level fragment isolation for sub-second interactivity across both desktop and mobile devices.

---

## ✨ Key Features

- **Dynamic Race Hero Banner & Key Takeaways:** Automatically highlights the race winner with official constructor color badges, overall fastest lap, top speed trap, biggest position gainer, and lowest tire degradation compound.
- **8 Interactive Analysis Views:**
  1. **Track Map:** Circuit layout visualization with corner apex markers, speed/gear overlays, and race neutralization (SC / VSC / Red Flag) timelines.
  2. **Stints & Tires:** Compound stint timelines, pit stop windows, and tire age distribution across the grid.
  3. **Speed Telemetry:** Multi-driver lap comparison across Speed, Throttle, Brake, Gear, and Delta time traces, with fastest-lap or custom lap selection.
  4. **Race Progression:** Lap-by-lap position changes, gap-to-leader evolution, and overtaking battles.
  5. **Tire Degradation (ML):** Fuel-corrected lap time regression modeling wear slope ($\text{s/lap}$) per compound.
  6. **Standings:** Full race classification, points scored, grid-to-finish deltas, and fastest lap awards.
  7. **Teammate Battles:** Intra-team qualifying/race head-to-head statistics, average stint pace, and championship point splits.
  8. **Ideal Lap:** Theoretical best lap synthesis combining each driver's fastest micro-sectors.
- **Mobile-Responsive Broadcast UI:** Custom CSS dark theme featuring obsidian card surfaces, Formula 1 crimson (`#E10600`) and telemetry cyan (`#00D2BE`) accents, and adaptive $2 \times 2$ KPI grids for narrow viewports.
- **Beginner Onboarding:** Built-in collapsible *"How to Read F1 Telemetry"* guide explaining braking zones, throttle traces, and delta curves.

---

## 🏗️ Architecture & Performance

To stay fast and reliable under cloud memory and API rate limits, the application separates offline data ingestion from live visualization:

```text
f1-telemetry-dashboard/
├── app.py                     # Main Streamlit UI, Hero Banner, and @st.fragment tab views
├── export_2026_showcase.py    # Offline ETL pipeline (FastF1 + OpenF1 REST fallback)
├── requirements.txt           # Pinned Python dependencies
├── showcase_data/             # Pre-sliced, columnar .parquet race datasets
└── utils/
    ├── __init__.py
    ├── data_loader.py         # Column-pruned Parquet loader & constructor color mappings
    ├── telemetry_math.py      # Corner apex detection, delta calculation & ML wear slopes
    └── plotting.py            # Plotly figure builders, insight engine & responsive chart wrapper
```

### Performance Optimizations
- **Column-Pruned Parquet Storage:** Telemetry files load only the 9 essential channels (`Driver`, `LapNumber`, `Distance`, `Speed`, `Throttle`, `Brake`, `nGear`, `X`, `Y`), cutting memory footprint and load times to milliseconds.
- **Lazy Session Loading:** Session telemetry is only read from disk when a telemetry-dependent tab is opened.
- **Tab-Level `@st.fragment` Isolation:** Changing driver comparisons, lap sliders, or filters updates only the active tab without re-rendering the entire dashboard.

---

## 🚀 Getting Started (Local Setup)

### 1. Clone the Repository
```bash
git clone https://github.com/CNY1702/f1-dashboard.git
cd f1-dashboard
```

### 2. Create a Virtual Environment & Install Dependencies
```bash
python -m venv .venv
```
* **Windows (PowerShell):**
  ```powershell
  .\.venv\Scripts\Activate.ps1
  ```
* **macOS / Linux:**
  ```bash
  source .venv/bin/activate
  ```

Install the required packages:
```bash
pip install --upgrade pip
pip install -r requirements.txt
```

### 3. Run the Dashboard
```bash
streamlit run app.py
```
Open `http://localhost:8501` in your browser.

---

## 📦 Updating Race Datasets (Offline ETL)

Pre-packaged 2026 Grand Prix datasets live in `showcase_data/` so the deployed app never stalls on external API rate limits or cloud cold-starts.

To export newly completed races without re-downloading existing rounds:
```bash
python export_2026_showcase.py
```
*(Pass `--force` only if you want to overwrite existing `.parquet` files.)*

---

## 🛠️ Tech Stack

- **Frontend & Runtime:** [Streamlit](https://streamlit.io/) (`>= 1.40` with `@st.fragment` and `width="stretch"`)
- **Data Visualization:** [Plotly](https://plotly.com/python/)
- **Telemetry & Timing APIs:** [FastF1](https://docs.fastf1.dev/) & [OpenF1 API](https://openf1.org/)
- **Data Processing & Storage:** Pandas, NumPy, SciPy, PyArrow (`.parquet`)