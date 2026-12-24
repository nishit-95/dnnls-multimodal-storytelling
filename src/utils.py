import os
import random
import math
import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import Dataset
import matplotlib.pyplot as plt


def set_seed(seed=42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


class SyntheticStoryDataset(Dataset):
    """
    Lightweight multimodal sequence dataset for fast pipeline verification.
    Replace __getitem__ with StoryReasoning image-text pairs once downloaded.
    """
    def __init__(self, num_samples=64, seq_len=3, img_size=224, target_img_size=64, text_len=32, vocab_size=1000):
        self.num_samples = num_samples
        self.seq_len = seq_len
        self.img_size = img_size
        self.target_img_size = target_img_size
        self.text_len = text_len
        self.vocab_size = vocab_size

    def __len__(self):
        return self.num_samples

    def __getitem__(self, idx):
        # Input sequence of K images and K text token sequences
        images = torch.rand(self.seq_len, 3, self.img_size, self.img_size)
        texts = torch.randint(1, self.vocab_size, (self.seq_len, self.text_len))
        # Target (K+1) image and text
        target_image = torch.rand(3, self.target_img_size, self.target_img_size)
        target_text = torch.randint(1, self.vocab_size, (self.text_len,))
        return images, texts, target_image, target_text


def compute_perplexity(text_loss):
    return math.exp(min(text_loss, 20.0))


def save_temporal_attention_heatmap(attn_weights, save_path="results/temporal_attention.png"):
    """
    Explainability 1: Plots which past frames (1..K) the model attended to.
    attn_weights: Tensor of shape (B, K)
    """
    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    weights_np = attn_weights.detach().cpu().numpy()

    plt.figure(figsize=(6, 4))
    plt.imshow(weights_np, cmap="viridis", aspect="auto")
    plt.colorbar(label="Attention Weight")
    plt.xlabel("Sequence Step (1 to K)")
    plt.ylabel("Sample Index in Batch")
    plt.title("Temporal Attention Weights for Step K+1 Prediction")
    plt.xticks(range(weights_np.shape[1]), [f"Step {i+1}" for i in range(weights_np.shape[1])])
    plt.tight_layout()
    plt.savefig(save_path, dpi=150)
    plt.close()


def save_gradcam_visual(model, image_tensor, save_path="results/gradcam_example.png"):
    """
    Explainability 2: Grad-CAM on the final conv block of ResNet-18 VisualEncoder.
    image_tensor: Tensor of shape (1, 3, H, W)
    """
    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    model.eval()

    # Temporarily enable gradients on the last conv block (layer4 = index 7 in features)
    target_layer = model.visual_encoder.features[7]
    for p in target_layer.parameters():
        p.requires_grad_(True)

    activations = []
    gradients = []

    def forward_hook(_, __, output):
        activations.append(output)

    def backward_hook(_, __, grad_output):
        gradients.append(grad_output[0])

    h_f = target_layer.register_forward_hook(forward_hook)
    h_b = target_layer.register_full_backward_hook(backward_hook)

    feat = model.visual_encoder(image_tensor)
    score = feat.norm()
    model.zero_grad()
    score.backward()

    h_f.remove()
    h_b.remove()

    act = activations[0].detach()       # (1, C, h, w)
    grad = gradients[0].detach()        # (1, C, h, w)
    weights = grad.mean(dim=(2, 3), keepdim=True)
    cam = F.relu((weights * act).sum(dim=1, keepdim=True))
    cam = F.interpolate(cam, size=image_tensor.shape[2:], mode="bilinear", align_corners=False)
    cam = cam.squeeze().cpu().numpy()
    cam = (cam - cam.min()) / (cam.max() - cam.min() + 1e-8)

    img_np = image_tensor.squeeze(0).permute(1, 2, 0).detach().cpu().numpy()
    img_np = np.clip(img_np, 0, 1)

    plt.figure(figsize=(8, 4))
    plt.subplot(1, 2, 1)
    plt.imshow(img_np)
    plt.title("Input Frame")
    plt.axis("off")

    plt.subplot(1, 2, 2)
    plt.imshow(img_np)
    plt.imshow(cam, cmap="jet", alpha=0.45)
    plt.title("ResNet-18 Grad-CAM")
    plt.axis("off")

    plt.tight_layout()
    plt.savefig(save_path, dpi=150)
    plt.close()


if __name__ == "__main__":
    set_seed(42)
    ds = SyntheticStoryDataset(num_samples=4)
    imgs, txts, tgt_img, tgt_txt = ds[0]
    print("Dataset sample shapes:", imgs.shape, txts.shape, tgt_img.shape, tgt_txt.shape)