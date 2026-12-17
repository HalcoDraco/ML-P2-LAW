# Threshold stopping rules and the trajectory dashboard

The first settle-detection study, before the learned heads of `src/law_refinement/adaptive_stopping/`. `stopping_rules.py` simulates threshold stopping rules (margin, entropy and change between passes, as in Prophet and SchED) on per-pass recordings. A rule is judged by whether it stops each problem only once its correctness has settled, with cross-validation. `index.html` (with `app.js`, `charts.js`, `stopping.js` and `style.css`) is a static page that plots every recording and the same rules. `build_dashboard.py` writes its data from the recordings.

The files are copied as they ran on the original repository layout. There, recordings came from `scripts/record_trajectories.py` (now `law_refinement.common.record_trajectories`) into `raw_data/<model>/<tag>/`, and the page read `dashboard/data/`. The recordings are not shipped.
