import streamlit as st
import torch
import torch.nn as nn
import torchvision.models as models
import torchvision.transforms as transforms
from PIL import Image
import os

st.set_page_config(page_title="EuroSAT AI", page_icon="🛰️")
st.title("🛰️ EuroSAT Jer Túrin Boljaw (ResNet18)")
st.write("Sputnik súwretin júkleń, model onıń qaysı kategoriyaǵa tiyisli ekenin anıqlaydı.")

@st.cache_resource
def load_model():
    device = torch.device('cpu')
    model = models.resnet18()
    model.fc = nn.Linear(model.fc.in_features, 10)
    
    model_path = 'eurosat_resnet18_fp16.pth'
    if os.path.exists(model_path):
        state_dict = torch.load(model_path, map_location=device)
    else:
        state_dict = torch.load('/content/eurosat_resnet18_fp16.pth', map_location=device)
        
    model.load_state_dict(state_dict)
    # CPU-da qáte shıqpawı ushın float32 formatına ótkeremiz
    model = model.float()
    model.eval()
    return model

model = load_model()

classes = ['AnnualCrop', 'Forest', 'HerbaceousVegetation', 'Highway', 'Industrial',
           'Pasture', 'PermanentCrop', 'Residential', 'River', 'SeaLake']

transform = transforms.Compose([
    transforms.Resize((64, 64)),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
])

uploaded_file = st.file_uploader("Súwretti tańlań (JPG, PNG)", type=["jpg", "jpeg", "png"])

if uploaded_file is not None:
    try:
        img = Image.open(uploaded_file).convert('RGB')
        st.image(img, caption="Júklengen súwret", use_container_width=True)
        
        tensor = transform(img).unsqueeze(0)
        with torch.no_grad():
            outputs = model(tensor)
            probabilities = torch.nn.functional.softmax(outputs[0], dim=0)
            
        top3_prob, top3_idx = torch.topk(probabilities, 3)
        st.subheader("Boljaw nátiyjeleri:")
        for i in range(3):
            st.write(f"**{classes[top3_idx[i]]}:** {top3_prob[i].item()*100:.2f}%")
    except Exception as e:
        st.error(f"Qátelik júz berdi: {str(e)}")