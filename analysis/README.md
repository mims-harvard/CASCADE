# Paper analyses

Code for the main results of the paper. All analyses start from a **frozen** pretrained CASCADE
model or its extracted cell embeddings (see the [main README](../README.md)). Set
`CASCADE_DATA_ROOT` / `CASCADE_CKPT_ROOT` first, and run everything from the repository root.

| Result | Code |
|---|---|
| **Fig. 2** Clinical and phenotypic prediction across HLCA, LuCA, SEA-AD and autism | [`benchmarking/multi_task_prediction.py`](benchmarking/multi_task_prediction.py) |
| **Fig. 3** Context ablation (single-context vs. all-contexts models) | [`benchmarking/context_ablation.py`](benchmarking/context_ablation.py) |
| **Fig. 4** Alzheimer's disease: cell-type importance and marker-gene recovery | [`alzheimers/`](alzheimers/) |
| **Fig. 5** Huntington's disease: phenotype prediction, cell-type importance, patient stratification | [`huntingtons/`](huntingtons/) |
| **Fig. 6** Thyroid hormone: gene-level explanations vs. reference gene sets | [`thyroid_hormone/`](thyroid_hormone/) |

## Benchmark and context ablation (Figs. 2–3)

```bash
# donor- and cell-level prediction on all four cohorts
python -m analysis.benchmarking.multi_task_prediction --dataset all --output-dir results/

# LuCA single-context vs. all-contexts models
python -m analysis.benchmarking.context_ablation --embeddings-base /path/to/luca_embeddings --output-dir results/
```

Baselines (Geneformer, scGPT, scVI, UCE, PaSCient, mcBERT) were run from their released
checkpoints; their frozen embeddings were evaluated with the same probes and donor splits.

## Alzheimer's disease (Fig. 4)

**Cell-type importance vs. literature.** Pairwise LLM-as-a-judge comparisons are converted to Elo
scores (requires `OPENROUTER_API_KEY`) and correlated with CASCADE cell-type importance. Run
`elo_score.py` for each resolution (`intermediate`, `major`) and mode (`ad`, `control`):

```bash
python -m analysis.alzheimers.elo_score --cell-types-csv cell_types_intermediate.csv --report-file ad_report.txt \
    --mode ad --out-csv results/results_intermediate_ad_elo.csv
python -m analysis.alzheimers.elo_loci_style_plots --elo-dir results/ --output-dir results/
```

**Marker-gene recovery.** The gene-level explainer is compared with differential-expression and
attention baselines against a literature marker reference (Kaufmann et al., 2022), in healthy
donors only.

```bash
DIR=$CASCADE_DATA_ROOT/SEATTLE/gene_explainer_validation
# DE baseline
python -m analysis.alzheimers.healthy_celltype_markers --h5ad-dir /path/to/adata \
    --output-dir $DIR/healthy_grouped_cell_type_markers --health-col disease --healthy-values 0
# attention baseline
python -m analysis.alzheimers.attention_baseline --transformer_checkpoint /path/to/ckpt.pt \
    --output_path $DIR/attention_baseline_ranks.csv --healthy_only
# AUROC of all three methods
python -m analysis.alzheimers.create_combined_gt_viz --data-dir $DIR --cascade-ranks /path/to/median_gene_ranks.csv
```

## Huntington's disease (Fig. 5)

```bash
# phenotype prediction (benign/pathogenic CAG repeat length, Vonsattel grade)
python -m analysis.huntingtons.donor_level_prediction --embeddings-path /path/to/HH_embeddings.pkl

# cell-type importance across VS grades
python -m analysis.huntingtons.vsgrade_importance_plot --vsgrade-npz VSGRADE.npz

# donor-level importance vs. clinical variables, and patient clustering
python -m analysis.huntingtons.correlations_forestplot --cag1-npz CAG_1.npz --cag2-npz CAG_2.npz --donor-info donors.csv
python -m analysis.huntingtons.clustering_analysis    --cag1-npz CAG_1.npz --cag2-npz CAG_2.npz --donor-info donors.csv
```

The `.npz` files hold the cross-attention weights of the trained patient module for each task,
exported with [`cascade/explainer/attention_analysis.py`](../cascade/explainer/attention_analysis.py).

## Thyroid hormone (Fig. 6)

A Python differential-expression baseline followed by an R pipeline. Run the scripts in
`thyroid_hormone/scripts/` in numeric order; paths are set in `00_config.R` and each script's
header lists its inputs and outputs.

| Step | Scripts |
|---|---|
| Reference gene sets | `0_build_external_ground_truth.R`, `05`, `05b`, `05c` |
| DE baseline | `03_m2_differential_expression.py` |
| Harmonise CASCADE and DE outputs; matched gene universes | `02`, `04`, `04b`, `06`, `07` |
| Aggregate per-cell gene rankings and benchmark against references | `08`, `09`, `11` |
| CASCADE vs. DE | `16a_run_cascade_vs_de_ranking_comparison.R` |
