<p align="center">
  <a href="https://zitniklab.hms.harvard.edu/CASCADE-website/">
    <img src="assets/banner.png" alt="CASCADE — Cross-System, Multi-Scale Single-Cell Foundation Model with Clinical Applications" width="100%">
  </a>
</p>

<h2 align="center">Single-cell models of biological context predict and explain patient phenotypes</h2>

<p align="center">
  <a href="https://zitniklab.hms.harvard.edu/CASCADE-website/"><img src="https://img.shields.io/badge/Project%20Page-zitniklab.hms.harvard.edu%2FCASCADE--website-14b8a6" alt="Project Page"></a>
  <a href="https://github.com/mims-harvard/CASCADE"><img src="https://img.shields.io/badge/Code-mims--harvard%2FCASCADE-181717?logo=github&logoColor=white" alt="Code"></a>
  <img src="https://img.shields.io/badge/Paper-bioRxiv%20coming%20soon-b31b1b?logo=arxiv&logoColor=white" alt="Paper (bioRxiv, coming soon)">
  <a href="https://huggingface.co/mims-harvard"><img src="https://img.shields.io/badge/%F0%9F%A4%97%20HuggingFace-mims--harvard-FFD21E" alt="HuggingFace"></a>
</p>

CASCADE is a context-aware single-cell foundation model. It represents each cell by its most up-
and down-regulated genes relative to reference cells from each biological context (cell type,
tissue, disease state, treatment), and aggregates a donor's cells through cross-attention to
predict patient phenotypes. CASCADE-Explainer attributes each prediction to **cells** (attention
weights) and **genes** (*in silico* perturbation of gene ranks).

<p align="center">
  <img src="assets/figure1_overview.png" alt="CASCADE model overview: context-aware tokenization, cell encoder, context-specific projectors, patient representation module, and the explainability module" width="900">
</p>

CASCADE was benchmarked on four cohorts (HLCA, LuCA, SEA-AD-Alzheimer, Velmeshev-ASD; 6.4 million cells
from 922 donors, 51 tasks, 8 baselines) and applied to three case studies: Alzheimer's disease,
Huntington's disease and thyroid hormone signalling in mouse cortex.

## Repository structure

```
CASCADE/
├── cascade/                # core model package
│   ├── model/                # transformer encoder and patient representation module
│   ├── explainer/            # CASCADE-Explainer, embedding extraction, prediction heads
│   ├── data/                 # context-aware tokenizer, contrastive sampler, donor splits
│   └── training/             # distributed pre-training
├── preprocessing/          # per-context median reference and tokenisation
├── analysis/               # key analyses from the paper (see analysis/README.md)
└── scripts/                # example SLURM launchers
```

## Installation

Tested with Python 3.9.

```bash
conda env create -f environment.yml && conda activate cascade
```

or with pip:

```bash
pip install torch==2.3.0+cu118 torchvision==0.18.0+cu118 torchaudio==2.3.0+cu118 \
    --extra-index-url https://download.pytorch.org/whl/cu118
pip install -r requirements.txt
```

## Data & pretrained models

Data and checkpoints are not stored in the repository; set `CASCADE_DATA_ROOT` and
`CASCADE_CKPT_ROOT` to point at them. Pretrained models, one per cohort, are on
[HuggingFace](https://huggingface.co/mims-harvard):

| Cohort | Model | Raw data |
|---|---|---|
| SEA-AD-Alzheimer | [mims-harvard/CASCADE-Alzheimer](https://huggingface.co/mims-harvard/CASCADE-Alzheimer) | [CZ CELLxGENE collection](https://cellxgene.cziscience.com/collections/1ca90a2d-2943-483d-b678-b809bf464c30) |
| Velmeshev-ASD (autism) | [mims-harvard/CASCADE-AUTISM](https://huggingface.co/mims-harvard/CASCADE-AUTISM) | [UCSC Cell Browser](https://cells.ucsc.edu/?ds=autism) |
| Thyroid hormone (mouse cortex) | [mims-harvard/CASCADE-THYROID](https://huggingface.co/mims-harvard/CASCADE-THYROID) | [CZ CELLxGENE collection](https://cellxgene.cziscience.com/collections/c450e15d-321a-42d6-986b-11409d04896d) |
| LuCA (Lung Cancer Atlas) | [mims-harvard/CASCADE-LUCA](https://huggingface.co/mims-harvard/CASCADE-LUCA) | [CZ CELLxGENE collection](https://cellxgene.cziscience.com/collections/6f6d381a-7701-4781-935c-db10d30de293) |
| HLCA (Human Lung Cell Atlas) | [mims-harvard/CASCADE-HLCA](https://huggingface.co/mims-harvard/CASCADE-HLCA) | [CZ CELLxGENE collection](https://cellxgene.cziscience.com/collections/edb893ee-4066-4128-9aec-5eb2b03f8287) |

In the code, `--dataset` uses short keys: `SEATTLE` (SEA-AD-Alzheimer), `AUTISM` (Velmeshev-ASD),
`LUCA`, `HLCA`, `HH` (Huntington's disease) and `M2` (thyroid hormone).

## Pretraining

1. **Preprocess**: standard QC and log-normalisation (e.g. Scanpy), with Ensembl IDs and gene
   types in `.var` and context labels in `.obs`. The paper's donor splits are in
   [`cascade/data/splits.py`](cascade/data/splits.py).
2. **Tokenise**: compute the per-context median reference
   ([`context_median_reference.py`](preprocessing/context_median_reference.py)), then tokenise
   ([`build_tokenizer_metadata.py`](preprocessing/build_tokenizer_metadata.py)).
3. **Pretrain** with [`cascade/training/train_ddp.py`](cascade/training/train_ddp.py). The first
   run (`--no-chunks_collator`) caches the tokenised data; drop the flag on later runs.

   ```bash
   torchrun --nproc_per_node=1 -m cascade.training.train_ddp \
       --list_data "$CASCADE_DATA_ROOT/HLCA/DISEASE/DISEASE-ID.dataset" \
       --dataset HLCA --no-chunks_collator --batch 32 --nlayers 12 --cell_emb_style avg-pool \
       --context_specific_projections --donors --DA --nepochs 50
   ```

   For multi-node training see [`scripts/hlca_multinode.sh`](scripts/hlca_multinode.sh).

## Inference

1. **Download a pretrained model.** The model page shows how to load it, together with the
   tokenizer and median files needed to tokenise new data.
   ```bash
   huggingface-cli download mims-harvard/CASCADE-HLCA --local-dir ./CASCADE-HLCA
   ```
2. **Extract cell embeddings** from a training checkpoint (`.pt`); see
   [`scripts/get_emb_parallel.sh`](scripts/get_emb_parallel.sh) for a multi-node version.
   ```bash
   torchrun --nproc_per_node=1 -m cascade.explainer.get_embeddings_parallel \
       --dataset HLCA --checkpoint /path/to/ckpt.pt --output-path /path/to/embeddings.pkl
   ```
3. **Predict phenotypes** from the frozen embeddings, e.g. the Fig. 2 benchmark:
   ```bash
   python -m analysis.benchmarking.multi_task_prediction --dataset HLCA
   ```
   Embedding paths per dataset are set in `DATASET_CONFIGS` at the top of the script.

To reproduce the paper's figures, see [`analysis/README.md`](analysis/README.md).

## Citation

```bibtex
@article{giunchiglia2026cascade,
  title   = {Single-cell models of biological context predict and explain patient phenotypes},
  author  = {Giunchiglia, Valentina and Queen, Owen and Lin, Xiang and Matuszek, Zaneta
             and Hochbaum, Daniel and Li, Michelle and Venkat, Aarthi and Abbadessa, Gianmarco
             and Rickord, Walker and Nicholas, Richard and Arlotta, Paola and Zitnik, Marinka},
  journal = {bioRxiv},
  year    = {2026},
  doi     = {TBD},
  url     = {TBD}
}
```

## Contact

Please open an [issue](https://github.com/mims-harvard/CASCADE/issues) or contact
[Valentina Giunchiglia](mailto:v.giunchiglia20@imperial.ac.uk) and
[Marinka Zitnik](mailto:marinka@hms.harvard.edu).
