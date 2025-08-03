#!/usr/bin/env python
# coding: utf-8

# In[4]:


import torch
import torch.nn as nn
import torch.nn.functional as F
import matplotlib.pyplot as plt
import time
import json
import os

# =============== ✅ U-Net Blocks =================

class DownBlock(nn.Module):
    def __init__(self, in_channels, out_channels):
        super().__init__()
        self.block = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, 3, padding=1),
            nn.GroupNorm(8, out_channels),
            nn.ReLU(inplace=True),
            nn.Conv2d(out_channels, out_channels, 3, padding=1),
            nn.GroupNorm(8, out_channels),
            nn.ReLU(inplace=True)
        )
        self.downsample = nn.Conv2d(out_channels, out_channels, 4, 2, 1)

    def forward(self, x):
        x = self.block(x)
        skip = x
        x = self.downsample(x)
        return x, skip


class UpBlock(nn.Module):
    def __init__(self, x_channels, skip_channels, out_channels):
        super().__init__()
        self.upsample = nn.ConvTranspose2d(x_channels, out_channels, 4, 2, 1)
        self.block = nn.Sequential(
            nn.Conv2d(out_channels + skip_channels, out_channels, 3, padding=1),
            nn.GroupNorm(8, out_channels),
            nn.ReLU(inplace=True),
            nn.Conv2d(out_channels, out_channels, 3, padding=1),
            nn.GroupNorm(8, out_channels),
            nn.ReLU(inplace=True)
        )

    def forward(self, x, skip):
        x = self.upsample(x)
        x = torch.cat([x, skip], dim=1)
        x = self.block(x)
        return x


class TimeEmbedding(nn.Module):
    def __init__(self, embed_dim):
        super().__init__()
        self.linear1 = nn.Linear(1, embed_dim)
        self.act = nn.SiLU()
        self.linear2 = nn.Linear(embed_dim, embed_dim)

    def forward(self, t):
        t = t.float().unsqueeze(-1)
        return self.linear2(self.act(self.linear1(t)))


# =============== ✅ Baseline DDPM UNet =================

class BaselineDDPM(nn.Module):
    def __init__(self, in_channels=3, base_channels=64):
        super().__init__()
        self.down1 = DownBlock(in_channels, base_channels)
        self.down2 = DownBlock(base_channels, base_channels * 2)
        self.down3 = DownBlock(base_channels * 2, base_channels * 4)

        self.bottleneck = nn.Sequential(
            nn.Conv2d(base_channels * 4, base_channels * 4, 3, padding=1),
            nn.GroupNorm(8, base_channels * 4),
            nn.ReLU(inplace=True),
            nn.Conv2d(base_channels * 4, base_channels * 4, 3, padding=1),
            nn.GroupNorm(8, base_channels * 4),
            nn.ReLU(inplace=True)
        )

        self.time_mlp = TimeEmbedding(base_channels * 4)
        self.time_proj = nn.Linear(base_channels * 4, base_channels * 4)

        self.up1 = UpBlock(x_channels=base_channels * 4, skip_channels=base_channels * 4, out_channels=base_channels * 2)
        self.up2 = UpBlock(x_channels=base_channels * 2, skip_channels=base_channels * 2, out_channels=base_channels)
        self.up3 = nn.Sequential(
            nn.Conv2d(base_channels, base_channels, 3, padding=1),
            nn.GroupNorm(8, base_channels),
            nn.ReLU(inplace=True),
            nn.Conv2d(base_channels, in_channels, 3, padding=1)
        )

    def forward(self, x_t, t):
        t_embed = self.time_mlp(t)
        t_embed = self.time_proj(t_embed).view(-1, t_embed.shape[1], 1, 1)

        x1, skip1 = self.down1(x_t)
        x2, skip2 = self.down2(x1)
        x3, skip3 = self.down3(x2)

        x3 = x3 + t_embed
        x = self.bottleneck(x3)

        x = self.up1(x, skip3)
        x = self.up2(x, skip2)
        x = self.up3(x)
        x = F.interpolate(x, size=(32, 32), mode="bilinear", align_corners=False)  # <- Add this


        features = {
            "shallow": skip1.detach(),
            "mid": skip2.detach(),
            "deep": skip3.detach()
        }

        return x, features


# =============== 🧪 Sampling & Metric Tracking =================

@torch.no_grad()
def ddpm_sampling(model, T=1000, img_size=32, device="cuda"):
    model.eval()
    nfe = 0
    x_t = torch.randn(1, 3, img_size, img_size).to(device)

    entropy_values = []
    similarity_shallow = []
    similarity_mid = []
    similarity_deep = []

    prev_features = None

    start_time = time.time()

    alpha = 0.999

    for t_step in reversed(range(1, T + 1)):
        t_tensor = torch.tensor([t_step], device=device)

        epsilon_theta, features = model(x_t, t_tensor)
        nfe += 1

        # DDPM update with fixed .sqrt() usage
        noise = torch.randn_like(x_t) if t_step > 1 else torch.zeros_like(x_t)

        sqrt_alpha_t = torch.sqrt(torch.tensor(alpha, device=device))
        sqrt_one_minus_alpha_t = torch.sqrt(torch.tensor(1 - alpha**t_step, device=device))

        x_t = (x_t - epsilon_theta * (1 - alpha) / sqrt_one_minus_alpha_t) / sqrt_alpha_t + noise

        # Entropy proxy
        entropy_values.append(torch.var(x_t).item())

        # Feature similarity
        if prev_features is not None:
            for key, storage in zip(["shallow", "mid", "deep"],
                                    [similarity_shallow, similarity_mid, similarity_deep]):
                prev = prev_features[key].flatten()
                curr = features[key].flatten()
                sim = F.cosine_similarity(prev, curr, dim=0).item()
                storage.append(sim)

        prev_features = features

    end_time = time.time()

    return {
        "x_0": x_t,
        "nfe": nfe,
        "wall_clock_time": end_time - start_time,
        "entropy": entropy_values,
        "similarity": {
            "shallow": similarity_shallow,
            "mid": similarity_mid,
            "deep": similarity_deep
        }
    }


# =============== 📊 Plotting & Saving =================

def save_metrics_and_plots(results, save_dir="results"):
    os.makedirs(save_dir, exist_ok=True)

    # Save metrics.json
    metrics = {
        "nfe": results["nfe"],
        "wall_clock_time": results["wall_clock_time"],
        "timestamp": time.strftime("%Y-%m-%d %H:%M:%S")
    }
    with open(os.path.join(save_dir, "metrics.json"), "w") as f:
        json.dump(metrics, f, indent=2)

    # Entropy Proxy Plot
    plt.plot(results["entropy"])
    plt.xlabel("Timestep")
    plt.ylabel("Entropy Proxy (Variance)")
    plt.title("Entropy Proxy Over Time")
    plt.savefig(os.path.join(save_dir, "entropy_proxy_plot.png"))
    plt.clf()

    # Feature Similarity Plot
    for key, values in results["similarity"].items():
        plt.plot(values, label=key)
    plt.xlabel("Timestep")
    plt.ylabel("Cosine Similarity")
    plt.title("Feature Similarity Over Time")
    plt.legend()
    plt.savefig(os.path.join(save_dir, "feature_similarity_plot.png"))
    plt.clf()

    print(f"📊 Metrics and plots saved in `{save_dir}`")


# =============== 🏁 Entry Point =================

if __name__ == "__main__":
    print("🚀 Running BaselineDDPM Sampling + Metrics...")

    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = BaselineDDPM().to(device)

    results = ddpm_sampling(model, T=1000, img_size=32, device=device)
    save_metrics_and_plots(results)

    print("✅ Done.")


# In[ ]:




