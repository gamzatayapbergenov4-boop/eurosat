import torch
import torch.nn as nn
import torchvision.models as models
import torchvision.transforms as transforms
from PIL import Image
import gradio as gr
import os

# 1. Modelni yuklash va float16 ga o'tkazish
device = torch.device('cpu')
model = models.resnet18()
num_ftrs = model.fc.in_features
model.fc = nn.Linear(num_ftrs, 10)

# Modelni yuklash va float16 formatda ishlashga sozlash
model_path = 'eurosat_resnet18_fp16.pth'
if os.path.exists(model_path):
    state_dict = torch.load(model_path, map_location=device)
else:
    state_dict = torch.load('/content/eurosat_resnet18_fp16.pth', map_location=device)

model.load_state_dict(state_dict)
model = model.half() # float16 rejimiga o'tkazish
model.eval()

# Klasslar ro'yxati
classes = ['AnnualCrop', 'Forest', 'HerbaceousVegetation', 'Highway', 'Industrial',
           'Pasture', 'PermanentCrop', 'Residential', 'River', 'SeaLake']

transform = transforms.Compose([
    transforms.Resize((64, 64)),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
])

def predict(image):
    if image is None:
        return "Iltimos, rasm yuklang!"
    try:
        img = image.convert('RGB')
        # Float16 formatidagi modelga tensor ham float16 bo'lishi kerak
        tensor = transform(img).unsqueeze(0).to(device).half()

        with torch.no_grad():
            outputs = model(tensor)
            probabilities = torch.nn.functional.softmax(outputs[0].float(), dim=0) # softmaxni float32 da hisoblaymiz

        results = {classes[i]: float(probabilities[i]) for i in range(10)}
        return results
    except Exception as e:
        return f"Xatolik yuz berdi: {str(e)}"

title = "🛰️ EuroSAT Yer Turini Bashorat Qilish (ResNet18 FP16)"
description = "Model hajmi GitHub-ga yuklash oson bo'lishi uchun 21.3 MB gacha qisqartirildi."

interface = gr.Interface(
    fn=predict,
    inputs=gr.Image(type="pil", label="Sun'iy yo'ldosh tasviri"),
    outputs=gr.Label(num_top_classes=3, label="Bashorat natijalari"),
    title=title,
    description=description
)

if __name__ == "__main__":
    interface.launch()