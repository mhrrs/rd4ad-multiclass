import torch
import torch.nn as nn
import torch.nn.functional as F


class CenterLoss(nn.Module):
    """Pulls each sample toward its class center in the latent space."""

    def __init__(self, num_classes, feat_dim):
        super().__init__()
        self.num_classes = num_classes
        self.feat_dim = feat_dim
        self.centers = nn.Parameter(torch.randn(num_classes, feat_dim) * 0.01)

    def forward(self, x, labels):
        current_centers = self.centers[labels]
        return torch.mean((x - current_centers) ** 2)


class C_KL_Loss(nn.Module):
    """
    Combined latent loss: KL divergence + center loss + inter-class separation.

    All components are dimension-normalized so that lambda values behave
    consistently regardless of feat_dim (256, 512, 2048, etc.).
    """

    def __init__(self, lambda_kl, lambda_center, lambda_inter,
                 num_classes, feat_dim, margin=1.0):
        super().__init__()
        self.lambda_kl = lambda_kl
        self.lambda_center = lambda_center
        self.lambda_inter = lambda_inter
        self.num_classes = num_classes
        self.feat_dim = feat_dim
        self.center_loss = CenterLoss(num_classes, feat_dim)
        self.margin = margin

    def forward(self, mu_pooled, logvar_pooled, labels):
        """
        Args:
            mu_pooled:     (B, feat_dim)
            logvar_pooled: (B, feat_dim)
            labels:        (B,) class/environment IDs
        Returns:
            total_latent: scalar loss
            components: dict with individual loss values for logging
        """
        # KL divergence against N(0, I) — mean over both batch AND dimensions
        kl_per_element = -0.5 * (1 + logvar_pooled - mu_pooled.pow(2) - logvar_pooled.exp())
        kl_loss = kl_per_element.mean()

        # Center loss (already mean-reduced over batch and dimensions)
        c_loss = self.center_loss(mu_pooled, labels)

        # Inter-class separation: use per-dimension distance for scale-invariance
        centers = self.center_loss.centers
        inter_class_loss = 0.0
        num_pairs = 0

        for i in range(self.num_classes):
            for j in range(i + 1, self.num_classes):
                # Mean squared difference per dimension (not L2 norm)
                dist_sq = torch.mean((centers[i] - centers[j]) ** 2)
                inter_class_loss = inter_class_loss + F.relu(self.margin - dist_sq)
                num_pairs += 1

        inter_class_loss = inter_class_loss / max(num_pairs, 1)

        total_latent = (
            self.lambda_kl * kl_loss
            + self.lambda_center * c_loss
            + self.lambda_inter * inter_class_loss
        )

        components = {
            "kl_loss": kl_loss.item(),
            "center_loss": c_loss.item(),
            "inter_class_loss": inter_class_loss.item() if isinstance(inter_class_loss, torch.Tensor) else inter_class_loss,
        }

        return total_latent, components
