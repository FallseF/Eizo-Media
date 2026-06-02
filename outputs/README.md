# Outputs

Running the experiment script writes generated results here.

Important files:

- `metrics.csv`: quantitative results for all synthetic stress tests.
- `run_info.json`: environment and model information.
- `command.txt`: command used for the run.
- `figures/*.png`: high-resolution visualizations for preview and Markdown.
- `figures/*.pdf`: vector / publication-style figures for the final report.

Small output figures and metrics can be committed for review. Large model files should not be committed. Prefer PDF figures in the final PDF report to avoid raster scaling artifacts.
