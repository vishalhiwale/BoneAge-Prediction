import argparse
from pathlib import Path

import torch
import torch.nn as nn
from PIL import Image
from torchvision import models, transforms


# ============================================================
# 1. CONFIGURATION
# ============================================================

MODEL_PATH = Path("model/best_model.pth")
IMAGE_SIZE = 224

device = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)

print("Using device:", device)


# ============================================================
# 2. DEFINE THE SAME MODEL USED DURING TRAINING
# ============================================================

class BoneAgeResNet50(nn.Module):
    def __init__(self):
        super().__init__()

        # No pretrained download is needed for inference.
        backbone = models.resnet50(weights=None)

        num_features = backbone.fc.in_features
        backbone.fc = nn.Identity()

        self.backbone = backbone

        self.regressor = nn.Sequential(
            nn.Linear(num_features + 1, 256),
            nn.ReLU(inplace=True),
            nn.Dropout(0.25),
            nn.Linear(256, 1)
        )

    def forward(self, images, sex):
        features = self.backbone(images)

        features = torch.cat(
            [features, sex.float().view(-1, 1)],
            dim=1
        )

        return self.regressor(features).squeeze(1)


# ============================================================
# 3. LOAD THE TRAINED MODEL
# ============================================================

def load_model():
    if not MODEL_PATH.is_file():
        raise FileNotFoundError(
            f"Model checkpoint not found: {MODEL_PATH.resolve()}\n"
            "Train the model first or update MODEL_PATH."
        )

    model = BoneAgeResNet50().to(device)

    # Checkpoints from your training notebook contain
    # model_state_dict.
    try:
        checkpoint = torch.load(
            MODEL_PATH,
            map_location=device,
            weights_only=True
        )
    except TypeError:
        # Compatibility with older PyTorch versions.
        checkpoint = torch.load(
            MODEL_PATH,
            map_location=device
        )

    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()

    print("Trained model loaded successfully.")
    if "val_mae_months" in checkpoint:
        print(
            "Saved validation MAE:",
            f'{checkpoint["val_mae_months"]:.2f} months'
        )

    return model


# ============================================================
# 4. PREPROCESS A SINGLE X-RAY IMAGE
# ============================================================

image_transform = transforms.Compose([
    transforms.Resize((IMAGE_SIZE, IMAGE_SIZE)),
    transforms.ToTensor(),
    transforms.Normalize(
        mean=[0.485, 0.456, 0.406],
        std=[0.229, 0.224, 0.225]
    )
])


def preprocess_image(image_path):
    image_path = Path(image_path)

    if not image_path.is_file():
        raise FileNotFoundError(
            f"Image not found: {image_path.resolve()}"
        )

    with Image.open(image_path) as img:
        image = img.convert("RGB")
        image_tensor = image_transform(image).unsqueeze(0)

    return image_tensor.to(device)


# ============================================================
# 5. PREDICT BONE AGE
# ============================================================

def predict_bone_age(image_path, gender, model):
    gender = gender.strip().lower()

    # Must match the encoding in the training notebook:
    # Male = 1, Female = 0.
    if gender in ("male", "m"):
        sex_value = 1.0
    elif gender in ("female", "f"):
        sex_value = 0.0
    else:
        raise ValueError(
            "Gender must be Male or Female."
        )

    image_tensor = preprocess_image(image_path)

    sex_tensor = torch.tensor(
        [sex_value],
        dtype=torch.float32,
        device=device
    )

    with torch.inference_mode():
        with torch.autocast(
            device_type=device.type,
            dtype=torch.float16,
            enabled=(device.type == "cuda")
        ):
            prediction = model(image_tensor, sex_tensor)

    # The training target is measured in months.
    predicted_months = max(0.0, prediction.item())
    predicted_years = predicted_months / 12.0

    return predicted_months, predicted_years


# ============================================================
# 6. RUN PREDICTION
# ============================================================

if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Predict bone age from one hand X-ray."
    )

    parser.add_argument(
        "--image",
        required=True,
        help="Path to the hand/wrist X-ray image"
    )

    parser.add_argument(
        "--gender",
        required=True,
        choices=["Male", "Female", "male", "female", "M", "F", "m", "f"],
        help="Gender of the patient"
    )

    args = parser.parse_args()

    model = load_model()

    months, years = predict_bone_age(
        args.image,
        args.gender,
        model
    )

    print("\n" + "=" * 40)
    print("BONE AGE PREDICTION")
    print("=" * 40)
    print(f"Input image : {args.image}")
    print(f"Gender      : {args.gender}")
    print(f"Bone age    : {months:.1f} months")
    print(f"Bone age    : {years:.2f} years")
    print("=" * 40)
    print(
        "Research estimate only; not a clinical diagnosis."
    )