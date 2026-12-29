# Multimodal Skin Lesion Screening

**Can a model rank skin lesions by risk more accurately if it also considers other lesions from the same patient?**

Tongji University · Data Mining · Four-person team · 2026<br>
**Zhengyan Jiang · ML Engineering & Interactive Visualization**

Our team compared six models on ISIC 2024 using five patient-level folds. The graph model ranked lesions best at high sensitivity, while image and metadata fusion led on precision–recall area. I built a pipeline to standardize outputs across models and an interactive dashboard to compare their performance and explore individual predictions. The dashboard runs without a GPU, raw images or trained model weights.

**[Try the interactive demo](https://williamjiang1014.github.io/data-mining-2026-skin-lesion/)** · [Run locally](#run-the-explorer) · [My contributions](#my-contributions) · [Project report](数据挖掘论文及ppt/final_v4.pdf) · [中文说明与完整复现步骤](README.zh-CN.md)

![ISIC results for six models. The graph model leads on partial AUC and AUROC, while multimodal fusion leads on AUPRC.](demo/comparison.svg)

## What the experiments show

- **High-sensitivity ranking.** LGKE-GNN, a heterogeneous graph neural network, connects lesions to patient context, attributes and visually similar lesions. Its mean normalized partial AUC at sensitivity ≥ 80% was **0.7794**, compared with **0.7393** for multimodal fusion.
- **Metric choice matters.** Only 294 of 217,477 ISIC samples were positive. Multimodal fusion achieved the highest precision–recall area (0.0765), ahead of LGKE-GNN (0.0708).
- **Transfer to PAD-UFES-20.** The images change from crops of 3D total-body photographs to smartphone photos. Mean AUROC was 0.4735 with direct transfer and 0.8547 after fine-tuning on PAD training folds. The latter measures adaptation using target data.

The [fold-level results](reports/tables/main_results.csv) and [external evaluation tables](demo/assets/) are included. This is a course research project for exploring recorded model behavior, not a clinical tool.

## My contributions

- **Experiment integration.** I standardized model outputs with a [data loader](src/skin_lesion_risk/demo/data_loader.py) and [snapshot pipeline](scripts/prepare_demo_assets.py), matching predictions for 100 examples across three models with their decision thresholds.
- **Interactive model analysis.** I built the [original Streamlit dashboard](src/skin_lesion_risk/demo/app.py) and [English explorer](demo/explorer.py) so readers can trace differences in aggregate metrics back to individual folds, subgroups and sample decisions.
- **Reproducibility and delivery.** I added a [smoke workflow](scripts/run_all.sh), [repository checks](tests/test_clone_ready.py) and [metric tests](tests/test_demo_overview_metrics.py) so teammates could verify a fresh checkout before the presentation.

## How the graph model works

![Image features and clinical metadata form a lesion vector. Relation-specific GraphSAGE adds context. The classifier combines the initial vector, graph context and prototype attention output.](demo/architecture.svg)

The [model](src/skin_lesion_risk/models/adapters/graph.py) uses both the original lesion vector and its graph context to decide how much weight to give each learned prototype. This lets the classifier use patterns shared across lesions while retaining the individual lesion’s features.

## Run the explorer

[Open the browser version](https://williamjiang1014.github.io/data-mining-2026-skin-lesion/) to explore the recorded results without installing anything.

The [local Streamlit edition](demo/explorer.py) reads the tables in this repository. No GPU, original images or trained weights are needed. From the repository root, use a fresh Python 3.13 environment.

```bash
python -m pip install -r demo/requirements.txt
python -m streamlit run demo/explorer.py
```

| View | Try this |
| --- | --- |
| Overview | Compare the graph model with multimodal fusion at high sensitivity. |
| Model comparison | Switch from partial AUC to AUPRC and inspect individual folds. |
| Sample explorer | Click **Load threshold example**, then switch to **Youden index**. The graph model’s decision changes while its score stays fixed. Filter for disagreements to compare models. |
| Robustness & fairness | Compare transfer settings, inspect subgroup counts and check how many folds support each graph variant. |

For training, evaluation and the original Chinese dashboard, see the [full reproduction guide](README.zh-CN.md).
