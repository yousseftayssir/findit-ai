# ai/image_engine.py

import torch
from PIL import Image
from sentence_transformers import SentenceTransformer, util
import clip


class ImageEngine:
    def __init__(self):
        # تحميل موديل CLIP
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self.model, self.preprocess = clip.load('ViT-B/32', device=self.device)

    def compute_image_similarity(self, image_path1: str, image_path2: str):

        image1 = self.preprocess(Image.open(image_path1).convert("RGB")).unsqueeze(0).to(self.device)
        image2 = self.preprocess(Image.open(image_path2).convert("RGB")).unsqueeze(0).to(self.device)

        with torch.no_grad():
            emb1 = self.model.encode_image(image1)
            emb2 = self.model.encode_image(image2)

        score = util.cos_sim(emb1, emb2).item()

        return max(0.0, min(1.0, float(score)))
