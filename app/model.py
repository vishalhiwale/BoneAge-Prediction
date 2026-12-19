from io import BytesIO
from pathlib import Path

import torch
import torch.nn as nn
from PIL import Image, UnidentifiedImageError
from torchvision import models, transforms



PROJECT_DIR = Path(__file__).resolve().parent.parent
MODEL_PATH = PROJECT_DIR / "model" / "outputs" / "best_model.pth"

IMAGE_SIZE = 224
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

print(f"Checkpoint path: {MODEL_PATH}")
print(f"Checkpoint exists: {MODEL_PATH.is_file()}")
if MODEL_PATH.is_file():
    print(f"Checkpoint size: {MODEL_PATH.stat().st_size:,} bytes")


class BoneAgeResNet50(nn.Module):
    def __init__(self):
        super().__init__()
        backbone = models.resnet50(weights=None)
        num_features = backbone.fc.in_features
        backbone.fc = nn.Identity()

        self.backbone = backbone
        self.regressor = nn.Sequential(
            nn.Linear(num_features + 1, 256),
            nn.ReLU(inplace=True),
            nn.Dropout(0.25),
            nn.Linear(256, 1),
        )

    def forward(self, images, sex):
        features = self.backbone(images)
        features = torch.cat(
            [features, sex.float().view(-1, 1)],
            dim=1,
        )
        return self.regressor(features).squeeze(1)


IMAGE_TRANSFORM = transforms.Compose([
    transforms.Resize((IMAGE_SIZE, IMAGE_SIZE)),
    transforms.ToTensor(),
    transforms.Normalize(
        mean=[0.485, 0.456, 0.406],
        std=[0.229, 0.224, 0.225],
    ),
])


def load_model():
    if not MODEL_PATH.is_file():
        raise FileNotFoundError(
            f"Trained checkpoint not found at: {MODEL_PATH}. "
            "Expected model/best_model.pth based on your project structure."
        )

    if MODEL_PATH.stat().st_size == 0:
        raise EOFError(
            f"Checkpoint is empty (0 bytes): {MODEL_PATH}. "
            "Copy the valid checkpoint that works with predict.py."
        )

    model = BoneAgeResNet50().to(DEVICE)

    # Match the checkpoint-loading approach from the working predict.py.
    try:
        checkpoint = torch.load(
            MODEL_PATH,
            map_location=DEVICE,
            weights_only=True,
        )
    except TypeError:
        # Older PyTorch versions do not accept weights_only.
        checkpoint = torch.load(MODEL_PATH, map_location=DEVICE)

    if not isinstance(checkpoint, dict):
        raise ValueError(
            "Checkpoint is not a dictionary. Inspect the checkpoint format "
            "used by the working predict.py."
        )

    if "model_state_dict" not in checkpoint:
        raise KeyError(
            "Checkpoint does not contain 'model_state_dict'. "
            "Use the same checkpoint format as the working predict.py."
        )

    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()

    print(f"Trained model loaded successfully on {DEVICE}.")
    if "val_mae_months" in checkpoint:
        print(f"Saved validation MAE: {checkpoint['val_mae_months']:.2f} months")

    return model


def predict_bone_age(image_bytes: bytes, gender: str, model):
    gender = gender.strip().lower()

    # Must match the training encoding: Male = 1, Female = 0.
    if gender in ("male", "m"):
        sex_value = 1.0
    elif gender in ("female", "f"):
        sex_value = 0.0
    else:
        raise ValueError("Gender must be Male or Female.")

    try:
        with Image.open(BytesIO(image_bytes)) as img:
            image_tensor = IMAGE_TRANSFORM(img.convert("RGB")).unsqueeze(0)
    except (UnidentifiedImageError, OSError) as exc:
        raise ValueError("Uploaded file is not a valid image.") from exc

    image_tensor = image_tensor.to(DEVICE)
    sex_tensor = torch.tensor(
        [sex_value],
        dtype=torch.float32,
        device=DEVICE,
    )

    with torch.inference_mode():
        with torch.autocast(
            device_type=DEVICE.type,
            # dtype=torch.float16,
            enabled=(DEVICE.type == "cuda"),
        ):
            prediction = model(image_tensor, sex_tensor)

    months = max(0.0, prediction.item())
    return months, months / 12.0
