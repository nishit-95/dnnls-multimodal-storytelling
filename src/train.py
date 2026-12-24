import os
import json
import yaml
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
import matplotlib.pyplot as plt

from model import MultimodalStoryModel
from utils import (
    set_seed,
    SyntheticStoryDataset,
    compute_perplexity,
    save_temporal_attention_heatmap,
    save_gradcam_visual,
)


def train_and_evaluate(fusion_type, config, device):
    set_seed(config["experiment"]["seed"])

    vocab_size = 1000
    dataset = SyntheticStoryDataset(
        num_samples=64,
        seq_len=config["data"]["sequence_length_k"],
        img_size=config["data"]["image_size"],
        text_len=32,
        vocab_size=vocab_size,
    )
    loader = DataLoader(dataset, batch_size=config["data"]["batch_size"], shuffle=True)

    model = MultimodalStoryModel(
        vocab_size=vocab_size,
        hidden_dim=config["model"]["hidden_dim"],
        fusion_type=fusion_type,
        dropout=config["model"]["dropout"],
    ).to(device)

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=config["training"]["learning_rate"],
        weight_decay=config["training"]["weight_decay"],
    )
    mse_loss_fn = nn.MSELoss()
    ce_loss_fn = nn.CrossEntropyLoss(ignore_index=0)
    scaler = torch.amp.GradScaler("cuda", enabled=(device.type == "cuda"))

    epochs = config["training"]["epochs"]
    print(f"\n--- Training [{fusion_type}] for {epochs} epochs on {device} ---")

    last_img_mse, last_txt_loss, last_attn, sample_img = 0.0, 0.0, None, None

    for epoch in range(1, epochs + 1):
        model.train()
        total_img_mse = 0.0
        total_txt_loss = 0.0

        for images, texts, target_img, target_txt in loader:
            images = images.to(device)
            texts = texts.to(device)
            target_img = target_img.to(device)
            target_txt = target_txt.to(device)

            optimizer.zero_grad()
            with torch.amp.autocast("cuda", enabled=(device.type == "cuda")):
                pred_img, pred_txt_logits, attn_weights = model(images, texts, target_txt)
                loss_img = mse_loss_fn(pred_img, target_img)
                loss_txt = ce_loss_fn(pred_txt_logits.view(-1, vocab_size), target_txt.view(-1))
                loss = loss_img + loss_txt

            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()

            total_img_mse += loss_img.item()
            total_txt_loss += loss_txt.item()
            last_attn = attn_weights
            sample_img = images[0, -1].unsqueeze(0)  # Last frame of first sample

        last_img_mse = total_img_mse / len(loader)
        last_txt_loss = total_txt_loss / len(loader)
        ppl = compute_perplexity(last_txt_loss)
        if epoch == 1 or epoch == epochs or epoch % 5 == 0:
            print(f"Epoch {epoch:02d}/{epochs} | Image MSE: {last_img_mse:.4f} | Text Loss: {last_txt_loss:.4f} | PPL: {ppl:.2f}")

    # Save explainability outputs for the improved model
    if fusion_type == "gated_cross_attention":
        save_temporal_attention_heatmap(last_attn, "results/temporal_attention.png")
        save_gradcam_visual(model, sample_img, "results/gradcam_example.png")

    return {
        "image_mse": round(last_img_mse, 4),
        "text_loss": round(last_txt_loss, 4),
        "perplexity": round(compute_perplexity(last_txt_loss), 2),
    }


def save_ablation_chart(results, save_path="results/ablation_comparison.png"):
    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    models = list(results.keys())
    mse_vals = [results[m]["image_mse"] for m in models]
    txt_vals = [results[m]["text_loss"] for m in models]

    fig, axes = plt.subplots(1, 2, figsize=(9, 4))
    axes[0].bar(models, mse_vals, color=["#4C72B0", "#55A868"])
    axes[0].set_title("Image Prediction MSE (Lower is Better)")
    axes[0].set_ylabel("MSE")

    axes[1].bar(models, txt_vals, color=["#4C72B0", "#55A868"])
    axes[1].set_title("Text Cross-Entropy Loss (Lower is Better)")
    axes[1].set_ylabel("Loss")

    plt.tight_layout()
    plt.savefig(save_path, dpi=150)
    plt.close()


def main():
    with open("config.yaml", "r") as f:
        config = yaml.safe_load(f)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    os.makedirs("results", exist_ok=True)

    results = {}
    for fusion_type in ["concat", "gated_cross_attention"]:
        results[fusion_type] = train_and_evaluate(fusion_type, config, device)

    with open("results/metrics.json", "w") as f:
        json.dump(results, f, indent=2)

    save_ablation_chart(results)
    print("\nSaved metrics to results/metrics.json and visuals to results/")
    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()