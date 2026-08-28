import torch
import torch.nn as nn
from torchvision import models, transforms
from PIL import Image


def classify_image(
    img_path,
    model,
    checkpoint_path,
    transform,
    device,
    class_names=("not_cancer", "cancer"),
):
    model.load_state_dict(torch.load(checkpoint_path, map_location=device))
    model.eval()

    image = Image.open(img_path).convert("RGB")
    x = transform(image).unsqueeze(0).to(device)

    with torch.no_grad():
        logits = model(x)
        probs = torch.softmax(logits, dim=1)[0]
        pred_idx = int(torch.argmax(probs).item())
        confidence = float(probs[pred_idx].item())

    return {
        "path": img_path,
        "pred_class": class_names[pred_idx],
        "pred_index": pred_idx,
        "confidence": confidence,
        "probs": {class_names[i]: float(probs[i]) for i in range(len(class_names))},
    }


if __name__ == "__main__":
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    val_test_transform = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize(
            mean=[0.485, 0.456, 0.406],
            std=[0.229, 0.224, 0.225],
        ),
    ])

    model = models.resnet18(weights=None)
    model.fc = nn.Linear(model.fc.in_features, 2)
    model = model.to(device)

    result = classify_image(
        img_path="-1-_jpg.rf.53eac29a51d6094f6d5dcdff51f77017.jpg",
        model=model,
        checkpoint_path="best_cancer_model.pth",
        transform=val_test_transform,
        device=device,
    )

    print(result)