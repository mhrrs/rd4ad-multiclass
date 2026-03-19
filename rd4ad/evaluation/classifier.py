import torch
import torch.nn.functional as F
import numpy as np
from sklearn.metrics import confusion_matrix, classification_report


class LatentClassifier:
    """
    Classifies images by nearest-center distance in the learned latent space.

    Uses the learned class centers from C_KL_Loss to assign each image
    to the class whose center is closest to its latent representation.
    """

    def __init__(self, model, c_kl_loss, class_names=None, device="cuda"):
        self.model = model
        self.centers = c_kl_loss.center_loss.centers.detach()  # (num_classes, feat_dim)
        self.num_classes = self.centers.shape[0]
        self.class_names = class_names or [f"class_{i}" for i in range(self.num_classes)]
        self.device = device

    @torch.no_grad()
    def predict(self, x):
        """
        Classify a batch of images.

        Args:
            x: (B, 3, H, W) input images
        Returns:
            pred_classes: (B,) predicted class indices
            distances: (B, num_classes) L2 distances to each center
            confidences: (B, num_classes) softmax confidence scores
        """
        self.model.eval()
        result = self.model(x.to(self.device))
        mu = result["bottleneck_out"]["mu"]
        mu_pooled = mu.mean(dim=[2, 3])  # (B, feat_dim)

        centers = self.centers.to(self.device)
        distances = torch.cdist(mu_pooled.unsqueeze(0), centers.unsqueeze(0)).squeeze(0)  # (B, num_classes)

        pred_classes = distances.argmin(dim=1)
        confidences = F.softmax(-distances, dim=1)

        return pred_classes, distances, confidences

    @torch.no_grad()
    def evaluate(self, test_loader, labels):
        """
        Evaluate classification accuracy on a test set.

        Args:
            test_loader: DataLoader yielding (images, _)
            labels: list of ground truth env_ids aligned with DataLoader order
        Returns:
            dict with accuracy, confusion_matrix, classification_report
        """
        all_preds = []
        for xb, _ in test_loader:
            pred_classes, _, _ = self.predict(xb)
            all_preds.extend(pred_classes.cpu().tolist())

        labels = np.array(labels[:len(all_preds)])
        preds = np.array(all_preds)

        acc = (preds == labels).mean()
        cm = confusion_matrix(labels, preds)
        report = classification_report(labels, preds, target_names=self.class_names)

        return {
            "accuracy": acc,
            "confusion_matrix": cm,
            "classification_report": report,
        }
