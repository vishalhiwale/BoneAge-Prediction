import kagglehub

model_handle = "vishal081/res-net-50-boneage-version-i/pyTorch/before_finetune"
file_to_download = "outputs/best_model.pth"
target_directory = "./model"

path = kagglehub.model_download(
    model_handle, 
    path=file_to_download, 
    output_dir=target_directory
)

print(f"File downloaded to: {path}")