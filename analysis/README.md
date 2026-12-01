# Paper analyses

Code for the main results. All analyses start from a frozen pretrained model or its cell
embeddings (see the [main README](../README.md)). Run from the repository root with
`CASCADE_DATA_ROOT` / `CASCADE_CKPT_ROOT` set.

| Figure | Code |
|---|---|
| **2** Benchmark across HLCA, LuCA, SEA-AD-Alzheimer and Velmeshev-ASD | [`benchmarking/`](benchmarking/) |
| **3** Context ablation | [`benchmarking/`](benchmarking/) |
| **4** Alzheimer's disease | [`alzheimers/`](alzheimers/) |
| **5** Huntington's disease | [`huntingtons/`](huntingtons/) |
| **6** Thyroid hormone | [`thyroid_hormone/`](thyroid_hormone/) |

## Benchmark and context ablation (Figs. 2–3)

```bash
python -m analysis.benchmarking.multi_task_prediction --dataset all --output-dir results/   # Fig. 2
python -m analysis.benchmarking.context_ablation --embeddings-base /path/to/luca_embeddings --output-dir results/   # Fig. 3b
```

Baselines were run from their released checkpoints and evaluated with the same probes and splits.

## Alzheimer's disease (Fig. 4)

**Cell-type importance vs. literature (4b,c).** LLM-as-a-judge Elo scores (requires
`OPENROUTER_API_KEY`), run once per resolution (`intermediate`, `major`) and mode (`ad`, `control`):

```bash
python -m analysis.alzheimers.elo_score --cell-types-csv cell_types_intermediate.csv --report-file ad_report.txt \
    --mode ad --out-csv results/results_intermediate_ad_elo.csv
python -m analysis.alzheimers.elo_loci_style_plots --elo-dir results/ --output-dir results/
```

**Marker-gene recovery (4f).** CASCADE-Explainer vs. DE and attention baselines, against the
Kaufmann et al. (2022) marker reference, in healthy SEA-AD-Alzheimer donors:

```bash
DIR=$CASCADE_DATA_ROOT/SEATTLE/gene_explainer_validation
python -m analysis.alzheimers.healthy_celltype_markers --h5ad-dir /path/to/adata \
    --output-dir $DIR/healthy_grouped_cell_type_markers --health-col disease --healthy-values 0   # DE
python -m analysis.alzheimers.attention_baseline --transformer_checkpoint /path/to/ckpt.pt \
    --output_path $DIR/attention_baseline.pkl --healthy_only    # attention (writes attention_baseline_ranks.csv)
python -m analysis.alzheimers.create_combined_gt_viz --data-dir $DIR --cascade-ranks /path/to/median_gene_ranks.csv
```

## Huntington's disease (Fig. 5)

```bash
# 5a: phenotype prediction, and the pseudobulk linear baseline
python -m analysis.huntingtons.donor_level_prediction --embeddings-path /path/to/HH_embeddings.pkl
python -m analysis.huntingtons.baseline_linear_regression --adata-path /path/to/HH.h5ad

# 5c: cell-type importance across VS grades
python -m analysis.huntingtons.vsgrade_importance_plot --vsgrade-npz VSGRADE.npz

# 5d-g: clinical associations, donor heatmaps, patient clustering
python -m analysis.huntingtons.correlations_forestplot --cag1-npz CAG_1.npz --cag2-npz CAG_2.npz --donor-info donors.csv
python -m analysis.huntingtons.donor_heatmaps         --cag1-npz CAG_1.npz --cag2-npz CAG_2.npz
python -m analysis.huntingtons.clustering_analysis    --cag1-npz CAG_1.npz --cag2-npz CAG_2.npz --donor-info donors.csv
```

The `.npz` files hold the patient module's attention weights per task, exported with
[`cascade/explainer/attention_analysis.py`](../cascade/explainer/attention_analysis.py).

## Thyroid hormone (Fig. 6)

A Python DE baseline followed by an R pipeline. Run `thyroid_hormone/scripts/` in numeric order;
paths are set in `00_config.R`. R packages: `tidyverse`, `data.table`, `janitor`, `here`, `readxl`,
`pROC`, `Seurat`, `biomaRt`, `org.Mm.eg.db`.

| Step | Scripts |
|---|---|
| Reference gene sets | `0`, `05`, `05b`, `05c` |
| DE baseline | `03_m2_differential_expression.py` |
| Harmonise outputs, matched gene universes | `02`, `04`, `04b`, `06`, `07` |
| Aggregate gene rankings, benchmark (6b) | `08`, `09`, `11` |
| CASCADE vs. DE: AUROC (6c), enrichment (6d,e) | `16a`, `16` |
| Cell-type-specific recovery (6f,g) | `19` |
