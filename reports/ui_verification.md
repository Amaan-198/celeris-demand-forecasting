# UI verification

Internal record of the v2 dashboard checks (moved out of the dashboard guide).

## 29 Nov 2026

All 14 pages were visually reviewed at 1440px and 960px, including the full story and its footer.
Key control checks covered all ordering cycles, accuracy model toggles, revenue, macro/EV/price
scenarios, procurement at P50 with zero lead time and P95 with six months, and exception-bar selection
and reset. The full suite passed **93 tests**; `ruff check` and `ruff format --check` passed.

The screenshot utility captures each page twice and keeps the second image. Its optional geometry
audit checks SVG text bounds, title/annotation collisions, KPI overflow and rendered exceptions; both
14-page sweeps passed. It supplements visual review: labels can still cover data or be clipped inside
a plot without crossing the figure's outer bounds.

```powershell
.venv/Scripts/python docs/screenshots.py --url http://localhost:8599 --audit
.venv/Scripts/python docs/screenshots.py --url http://localhost:8599 --width 960 --out outputs/ui-narrow --audit
```

**Local memory check (Windows).** From a fresh server, a 14-page 960px sweep using the menu peaked at
1.30 GiB resident memory, with 2.02 GiB private allocation at the end. After the 1440px sweep and focused
browser checks, the resident peak was 1.84 GiB, with 2.56 GiB private allocation at the end. Resident
memory and private allocation measure different things. These workloads include screenshot sessions;
they do not establish a Streamlit Cloud memory budget. No v2 deployment was performed. The cascading
filters now cache distinct relationships instead of copying the complete history and forecast for
each of five controls on every rerun.
