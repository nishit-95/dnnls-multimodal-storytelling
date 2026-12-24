# Pre-Registered Project Plan

## 1. Hypothesis
Replacing standard concatenation-based multimodal fusion with **Gated Cross-Modal Attention** will improve narrative coherence and next-step prediction accuracy on the StoryReasoning dataset by allowing the model to dynamically align relevant visual regions with corresponding text descriptions before temporal modelling.

## 2. Baseline vs. Proposed Innovation
- **Baseline:** ResNet-18 Visual Encoder + LSTM Text Encoder + Concatenation Fusion + LSTM Sequence Model + Standard Attention + Dual Decoders.
- **Proposed Modification:** Gated Cross-Modal Attention Fusion module between visual and text embeddings, paired with mixed-precision training (FP16) for memory efficiency.

## 3. Evaluation 
- **Text Metrics:** BLEU-4, Perplexity, and Cosine Similarity of generated vs. ground-truth embeddings.
- **Visual Metrics:** MSE / SSIM (or LPIPS) between predicted and target image features/reconstructions.
- **Ablation:** Direct comparison of Baseline (Concatenation) vs. Improved (Gated Cross-Modal Attention) under identical seeds and hyperparameters.

## 4. Explainability Plan
1. **Grad-CAM** on the final convolutional layer of the ResNet-18 visual encoder to visualize salient image regions.
2. **Temporal Attention Heatmaps** to show which prior frames (1 to K) the model attends to when predicting step K+1.
