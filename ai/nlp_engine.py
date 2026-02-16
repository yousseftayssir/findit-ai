from deep_translator import GoogleTranslator
from langdetect import detect
from typing import List, Union
from sentence_transformers import SentenceTransformer
from sklearn.metrics.pairwise import cosine_similarity
from transformers import pipeline
import numpy as np
import re


COLOR_KEYWORDS = {
    "red": ["red", "احمر"],
    "blue": ["blue", "ازرق"],
    "green": ["green", "اخضر"],
    "black": ["black", "اسود"],
    "white": ["white", "ابيض"],
    "yellow": ["yellow", "اصفر"],
    "grey": ["grey", "gray", "رمادي"],
}


class SemanticTextEngine:
    def __init__(self):

        # 🔥 أفضل موديل similarity حاليًا مستقر
        self.model = SentenceTransformer(
            "sentence-transformers/all-mpnet-base-v2"
        )

        # 🔥 zero-shot خفيف ومستقر
        self.classifier = pipeline(
            "zero-shot-classification",
            model="valhalla/distilbart-mnli-12-3"
        )

        self.categories = [
            "animal",
            "vehicle",
            "electronics",
            "clothing",
            "accessory",
            "bag",
            "document",
            "food",
            "other"
        ]

    # ===================================================
    # Translation
    # ===================================================
    def _translate_if_needed(self, text1: str, text2: str):
        try:
            lang1 = detect(text1)
            lang2 = detect(text2)

            if lang1 != "en":
                text1 = GoogleTranslator(
                    source=lang1,
                    target="en"
                ).translate(text1)

            if lang2 != "en":
                text2 = GoogleTranslator(
                    source=lang2,
                    target="en"
                ).translate(text2)

        except Exception:
            pass

        return text1, text2

    # ===================================================
    # Classification (soft reasoning)
    # ===================================================
    def _classify_text(self, text: str):
        result = self.classifier(text, self.categories)
        labels = result["labels"]
        scores = result["scores"]

        return dict(zip(labels, scores))


    # ===================================================
    # Color Extraction
    # ===================================================
    def _extract_color(self, text: str):
        text = text.lower()
        for canonical_color, variations in COLOR_KEYWORDS.items():
            for variant in variations:
                if variant in text:
                    return canonical_color
        return None

    # ===================================================
    # Number Extraction
    # ===================================================
    def _extract_numbers(self, text: str):
        return re.findall(r'\d+', text)

    # ===================================================
    # Embedding
    # ===================================================
    def encode(self, texts: Union[str, List[str]]) -> np.ndarray:
        if isinstance(texts, str):
            texts = [texts]

        embeddings = self.model.encode(
            texts,
            convert_to_numpy=True,
            normalize_embeddings=True
        )

        return np.array(embeddings)

    # ===================================================
    # Main Similarity Logic (FINAL VERSION)
    # ===================================================
    def compute_similarity_score(self, text1: str, text2: str) -> float:

        text1, text2 = self._translate_if_needed(text1, text2)

        # ---------- Category Check ----------
        dist1 = self._classify_text(text1)
        dist2 = self._classify_text(text2)

        # نشوف أعلى 2 categories لكل واحد
        top1 = sorted(dist1, key=dist1.get, reverse=True)[:2]
        top2 = sorted(dist2, key=dist2.get, reverse=True)[:2]

        # لو مفيش أي تقاطع بينهم → رفض
        if not set(top1).intersection(set(top2)):
            return 0.05


        # ---------- Semantic Similarity ----------
        embeddings = self.encode([text1, text2])
        score = cosine_similarity(
            embeddings[0:1],
            embeddings[1:2]
        )[0][0]

        # ---------- Attribute Matching ----------

        # Extract numbers
        nums1 = set(self._extract_numbers(text1))
        nums2 = set(self._extract_numbers(text2))

        # Extract colors
        color1 = self._extract_color(text1)
        color2 = self._extract_color(text2)

        # Word overlap (dynamic – بدون ليست ثابتة)
        words1 = set(text1.lower().split())
        words2 = set(text2.lower().split())

        common_words = words1.intersection(words2)
        overlap_ratio = len(common_words) / max(1, len(words1))

        # Boost لو فيه تشابه عالي في الكلمات
        if overlap_ratio > 0.3:
            score += 0.05

        # Number logic
        if nums1 and nums2:
            if nums1 == nums2:
                score += 0.07
            else:
                score *= 0.5

        # Color logic
        if color1 and color2:
            if color1 == color2:
                score += 0.05
            else:
                score *= 0.6

        return float(max(0.0, min(1.0, score)))
    # ===================================================
    # Ranking
    # ===================================================
    def rank_candidate_reports(self, query: str,
                               candidates: List[str],
                               top_k: int = 5):

        if not candidates:
            return []

        results = []

        for candidate in candidates:
            score = self.compute_similarity_score(query, candidate)
            results.append({
                "candidate": candidate,
                "score": score
            })

        results.sort(key=lambda x: x["score"], reverse=True)

        return results[:top_k]
