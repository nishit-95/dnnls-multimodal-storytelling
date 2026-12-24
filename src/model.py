import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision import models


class VisualEncoder(nn.Module):
    """ResNet-18 CNN feature extractor (frozen backbone optional for 6GB VRAM)."""
    def __init__(self, embed_dim=512, freeze_backbone=True):
        super().__init__()
        resnet = models.resnet18(weights=models.ResNet18_Weights.DEFAULT)
        self.features = nn.Sequential(*list(resnet.children())[:-1])  # (B, 512, 1, 1)
        if freeze_backbone:
            for param in self.features.parameters():
                param.requires_grad = False
        self.proj = nn.Linear(512, embed_dim)

    def forward(self, x):
        # x: (B, 3, H, W)
        feat = self.features(x).flatten(1)
        return self.proj(feat)


class TextEncoder(nn.Module):
    """LSTM-based text encoder."""
    def __init__(self, vocab_size, embed_dim=256, hidden_dim=512, num_layers=1):
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, embed_dim, padding_idx=0)
        self.lstm = nn.LSTM(embed_dim, hidden_dim, num_layers=num_layers, batch_first=True)

    def forward(self, x):
        # x: (B, L)
        emb = self.embedding(x)
        _, (h_n, _) = self.lstm(emb)
        return h_n[-1]  # (B, hidden_dim)


class GatedCrossModalFusion(nn.Module):
    """Innovation: Gated Cross-Modal Attention between visual and text features."""
    def __init__(self, dim=512, num_heads=4, dropout=0.2):
        super().__init__()
        self.cross_attn = nn.MultiheadAttention(dim, num_heads, dropout=dropout, batch_first=True)
        self.gate = nn.Sequential(
            nn.Linear(dim * 2, dim),
            nn.Sigmoid()
        )
        self.norm = nn.LayerNorm(dim)

    def forward(self, v_feat, t_feat):
        # v_feat, t_feat: (B, D) -> (B, 1, D)
        v = v_feat.unsqueeze(1)
        t = t_feat.unsqueeze(1)
        attn_out, _ = self.cross_attn(query=t, key=v, value=v)
        attn_out = attn_out.squeeze(1)

        g = self.gate(torch.cat([v_feat, t_feat], dim=-1))
        fused = g * attn_out + (1 - g) * t_feat
        return self.norm(fused)


class TemporalAttention(nn.Module):
    """Attends over the K sequence steps and returns weights for explainability."""
    def __init__(self, hidden_dim=512):
        super().__init__()
        self.attn = nn.Linear(hidden_dim, 1)

    def forward(self, seq_out):
        # seq_out: (B, K, D)
        scores = self.attn(seq_out).squeeze(-1)  # (B, K)
        weights = F.softmax(scores, dim=-1)      # (B, K)
        context = torch.bmm(weights.unsqueeze(1), seq_out).squeeze(1)  # (B, D)
        return context, weights


class ImageDecoder(nn.Module):
    """Lightweight ConvTranspose2d decoder generating (B, 3, 64, 64) preview images."""
    def __init__(self, latent_dim=512):
        super().__init__()
        self.fc = nn.Linear(latent_dim, 256 * 4 * 4)
        self.net = nn.Sequential(
            nn.ConvTranspose2d(256, 128, 4, stride=2, padding=1),  # 8x8
            nn.BatchNorm2d(128),
            nn.ReLU(True),
            nn.ConvTranspose2d(128, 64, 4, stride=2, padding=1),   # 16x16
            nn.BatchNorm2d(64),
            nn.ReLU(True),
            nn.ConvTranspose2d(64, 32, 4, stride=2, padding=1),    # 32x32
            nn.BatchNorm2d(32),
            nn.ReLU(True),
            nn.ConvTranspose2d(32, 3, 4, stride=2, padding=1),     # 64x64
            nn.Sigmoid()
        )

    def forward(self, z):
        x = self.fc(z).view(-1, 256, 4, 4)
        return self.net(x)


class TextDecoder(nn.Module):
    """LSTM decoder generating next-step text token logits."""
    def __init__(self, vocab_size, latent_dim=512, embed_dim=256):
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, embed_dim, padding_idx=0)
        self.lstm = nn.LSTM(embed_dim, latent_dim, batch_first=True)
        self.fc_out = nn.Linear(latent_dim, vocab_size)

    def forward(self, context, target_tokens):
        # context: (B, D), target_tokens: (B, L)
        emb = self.embedding(target_tokens)
        h0 = context.unsqueeze(0)
        c0 = torch.zeros_like(h0)
        out, _ = self.lstm(emb, (h0, c0))
        return self.fc_out(out)  # (B, L, vocab_size)


class MultimodalStoryModel(nn.Module):
    """Full multimodal sequence model supporting baseline and gated cross-attention."""
    def __init__(self, vocab_size, hidden_dim=512, fusion_type="concat", dropout=0.2):
        super().__init__()
        self.fusion_type = fusion_type
        self.visual_encoder = VisualEncoder(embed_dim=hidden_dim)
        self.text_encoder = TextEncoder(vocab_size=vocab_size, hidden_dim=hidden_dim)

        if fusion_type == "gated_cross_attention":
            self.fusion = GatedCrossModalFusion(dim=hidden_dim, dropout=dropout)
        else:
            self.fusion = nn.Sequential(
                nn.Linear(hidden_dim * 2, hidden_dim),
                nn.ReLU(),
                nn.Dropout(dropout)
            )

        self.sequence_model = nn.LSTM(hidden_dim, hidden_dim, num_layers=2, batch_first=True, dropout=dropout)
        self.temporal_attention = TemporalAttention(hidden_dim=hidden_dim)
        self.image_decoder = ImageDecoder(latent_dim=hidden_dim)
        self.text_decoder = TextDecoder(vocab_size=vocab_size, latent_dim=hidden_dim)

    def forward(self, images, texts, target_texts):
        # images: (B, K, 3, H, W), texts: (B, K, L), target_texts: (B, L_tgt)
        B, K, C, H, W = images.shape
        fused_seq = []

        for t in range(K):
            v_feat = self.visual_encoder(images[:, t])
            t_feat = self.text_encoder(texts[:, t])
            if self.fusion_type == "gated_cross_attention":
                fused = self.fusion(v_feat, t_feat)
            else:
                fused = self.fusion(torch.cat([v_feat, t_feat], dim=-1))
            fused_seq.append(fused)

        fused_seq = torch.stack(fused_seq, dim=1)       # (B, K, D)
        seq_out, _ = self.sequence_model(fused_seq)     # (B, K, D)
        context, attn_weights = self.temporal_attention(seq_out)

        pred_img = self.image_decoder(context)
        pred_text_logits = self.text_decoder(context, target_texts)
        return pred_img, pred_text_logits, attn_weights


if __name__ == "__main__":
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    dummy_imgs = torch.randn(2, 3, 3, 224, 224, device=device)
    dummy_txts = torch.randint(0, 1000, (2, 3, 32), device=device)
    dummy_tgt = torch.randint(0, 1000, (2, 32), device=device)

    for mode in ["concat", "gated_cross_attention"]:
        model = MultimodalStoryModel(vocab_size=1000, fusion_type=mode).to(device)
        pred_img, pred_txt, weights = model(dummy_imgs, dummy_txts, dummy_tgt)
        print(f"[{mode}] img: {pred_img.shape}, txt: {pred_txt.shape}, attn: {weights.shape}")