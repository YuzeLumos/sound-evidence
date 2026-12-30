# Sound Evidence figures

The [rendered folder](rendered/) contains the seven paper figures in PDF and PNG.
The five statistical plots also have SVG exports.
Figures [1](editable/Figure_1.pptx) and [3](editable/Figure_3.pptx) are editable
PowerPoint diagrams. The script redraws Figures 2 and 4–7 from the included
measurements. It runs offline without audio, checkpoints or a GPU.

## Redraw the plots

Run from the repository root in a Python environment. The paper outputs were
verified with Python 3.13.5, Matplotlib 3.10.0, NumPy 2.1.3 and Arial on Windows.

```sh
python -m pip install matplotlib==3.10.0 numpy==2.1.3
python figures/draw.py --all-formats --out figures/generated
```

The default palette matches the paper. Omit `--all-formats` for PDF only.
The script uses Arial when installed, then Liberation Sans or DejaVu Sans.
Use `--font "DejaVu Sans"` to choose a font explicitly. Wider fonts can change
the width of the heatmaps. The original paper exports stay in `rendered/`.

## Plot inputs

| Figure | Data | Interpretation |
| --- | --- | --- |
| 2 | [Diagnostic matrices](data/figure_data_paper.json) | AUROC. Rows follow AD, SA, PI, LT and SSL. The two transfer matrices use the first four tasks as columns. The figure masks the SSL native score and both transfer diagonals. |
| 4 | [Task results](data/figure4_current_42_cells.csv) | Macro-AUROC in percent. The CSV uses SFV for SV. Empty SD fields indicate one run. |
| 5 | [Probe results](data/probe300_family_summary.csv) | Mean CPS by method, probe and training budget on the 300-speaker evaluation. |
| 6 | [Capacity sweep](data/figure6_plot_data.csv) | Path-change F1 at six scales. The script checks the mean and sample SD against the three seed scores. |
| 7 | [Corpus shift](data/domain_shift_plot_data.csv) | Means and sample SDs by recording condition for VCTK and DAPS. |

## Editable diagrams

- [Figure 1, approaches to audio forensics](editable/Figure_1.pptx)
- [Figure 3, Formation-Aligned Representation](editable/Figure_3.pptx)

These are the original slide elements, including the equation objects. The PDF exports preserve the paper appearance on systems without the source fonts.
