\# Visual Storytelling with Gated Cross-Modal Attention



\## Quick Links

\- \*\*\[Experiments Notebook](experiments.ipynb)\*\* - Full experimental workflow

\- \*\*\[Project Plan](PROJECT\_PLAN.md)\*\* - Pre-registered hypothesis and evaluation plan

\- \*\*\[Ablation Results](results/metrics.json)\*\* - Baseline vs. Improved metrics



\## Innovation Summary

\*\*I replaced standard concatenation-based multimodal fusion with a Gated Cross-Modal Attention module, allowing visual and textual features to dynamically weight each other before temporal sequence modelling.\*\*



\## Key Results

| Metric | Baseline (Concat) | Improved (Gated Cross-Attn) | Change |

| :--- | :---: | :---: | :---: |

| Image MSE | `0.0841` | `0.0841` | `0.00%` |

| Text Loss | `6.5974` | `6.6019` | `+0.07%` |

| Perplexity | `733.15` | `736.48` | `+0.45%` |



!\[Ablation Comparison](results/ablation\_comparison.png)



\## Most Important Finding

> On the initial synthetic verification dataset, both architectures converge to equivalent baselines (Image MSE `0.0841`, Perplexity `\~733–736`), confirming end-to-end training stability under FP16 mixed precision before scaling to the real StoryReasoning dataset.



\## Explainability

1\. \*\*Temporal Attention Heatmap:\*\* Visualizes which prior frames ($1 \\dots K$) contributed most to predicting step $K+1$.

&#x20;  !\[Temporal Attention](results/temporal\_attention.png)

2\. \*\*ResNet-18 Grad-CAM:\*\* Highlights the salient visual regions in the input frame driving the visual encoder's representation.

&#x20;  !\[Grad-CAM](results/gradcam\_example.png)



\## How to Reproduce

1\. `pip install -r requirements.txt`

2\. Open and run `experiments.ipynb` (or run `python src/train.py` directly)

3\. Inspect outputs in `results/`



\## AI Transparency Statement (AITS 2 – AI for Shaping)

\- \*\*AITS Descriptor:\*\* AITS 2 – AI for Shaping.

\- \*\*How AI was used:\*\* AI tools were used to assist with structuring the repository layout, debugging PyTorch/CUDA configuration issues, and refining the clarity of documentation.

\- \*\*Critical Engagement \& Own Contribution:\*\* I designed the experimental setup, verified all architectural components and tensor dimensions locally on my GPU, ran the ablation experiments, and critically evaluated all code and outputs against the module learning outcomes.

