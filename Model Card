---
# For reference on model card metadata, see the spec:
# https://github.com/huggingface/hub-docs/blob/main/modelcard.md?plain=1
# Doc / guide: https://huggingface.co/docs/hub/model-cards
model_name: TL-GNet
tags:
- graph-neural-network
- gravity-model
- pedestrian-flow
- urban-mobility
- transfer-learning
license: mit
---

# Model Card for TL-GNet

## Model Summary

**TL-GNet (Transferable Graph Laplacian Gravity Network)** is a graph-structured neural network designed to estimate pedestrian origin–destination flows by combining gravity modeling principles with graph Laplacian regularization. The model emphasizes spatial transferability and robustness in data-scarce urban contexts.

---

## Model Details

### Model Description

TL-GNet integrates traditional gravity models with neural networks and graph Laplacian constraints to capture spatial structure, network topology, and urban form effects in pedestrian mobility. The model is designed to generalize across cities without retraining and performs particularly well for low-volume pedestrian flows.

- **Developed by:** Fanmdi (GitHub) / Research team led by M. Saberi, F. Nourmohammadi, T. H. Rashidi
- **Funded by [optional]:** Not specified
- **Shared by [optional]:** Fanmdi (GitHub)
- **Model type:** Graph Neural Network with Laplacian regularization and gravity formulation
- **Language(s) (NLP):** Not applicable
- **License:** MIT
- **Finetuned from model [optional]:** Not applicable

### Model Sources

- **Repository:** https://github.com/fanmdi/TL-GNet
- **Paper:** https://doi.org/10.21203/rs.3.rs-7414543/v1
- **Demo:** Not available

---

## Uses

### Direct Use

- Estimating pedestrian OD flows between spatial zones
- Urban mobility analysis and pedestrian planning
- Transferable flow prediction across cities without retraining

### Downstream Use

- Integration into activity-based or agent-based transport models
- Scenario analysis for urban design and infrastructure changes
- Destination choice and pedestrian demand modeling pipelines

### Out-of-Scope Use

- Real-time pedestrian tracking
- Individual-level trajectory prediction
- Safety-critical or enforcement applications
- Applications requiring personal or identifiable mobility data

---

## Bias, Risks, and Limitations

- The model relies on aggregated spatial and land-use features and does not capture individual behavioral heterogeneity.
- Performance depends on the quality of the spatial network and zone system used.
- The model has been validated on a limited number of cities and may require careful interpretation when applied to very different urban contexts.

### Recommendations

Users should ensure appropriate spatial zoning, consistent feature engineering, and careful interpretation of transferability results when applying the model to new cities or datasets.

---

## How to Get Started with the Model

```bash
git clone https://github.com/fanmdi/TL-GNet
cd TL-GNet
pip install -r requirement.text
