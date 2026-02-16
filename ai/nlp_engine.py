# ai/nlp_engine.py

from deep_translator import GoogleTranslator
from langdetect import detect
from typing import List, Union
from sentence_transformers import SentenceTransformer
from sklearn.metrics.pairwise import cosine_similarity
import numpy as np
import re


class SemanticTextEngine:
    def __init__(self, model_name: str = "paraphrase-multilingual-MiniLM-L12-v2"):
        # تحميل الموديل مرة واحدة فقط عند تشغيل السيرفر
        self.model = SentenceTransformer("intfloat/multilingual-e5-base")

    # -----------------------------
    # Text Normalization (Arabic + English)
    # -----------------------------
    def _normalize_arabic(self, text: str) -> str:
        # إزالة التشكيل
        text = re.sub(r'[ؗ-ًؚ-ْ]', '', text)

        # توحيد الحروف
        text = re.sub(r'[إأآ]', 'ا', text)
        text = re.sub(r'ى', 'ي', text)
        text = re.sub(r'ؤ', 'و', text)
        text = re.sub(r'ئ', 'ي', text)
        text = re.sub(r'ة', 'ه', text)

        return text

    def _normalize_numbers(self, text: str) -> str:
        arabic_nums = "٠١٢٣٤٥٦٧٨٩"
        english_nums = "0123456789"
        translation_table = str.maketrans(arabic_nums, english_nums)
        return text.translate(translation_table)

    def _preprocess(self, text: str) -> str:
        if not text:
            return ""

        text = text.strip().lower()
        text = self._normalize_arabic(text)
        text = self._normalize_numbers(text)

        # إزالة الرموز
        text = re.sub(r'[^\w\s]', ' ', text)

        # إزالة المسافات الزائدة
        text = re.sub(r'\s+', ' ', text)

        return text.strip()

    # -----------------------------
    # Encoding
    # -----------------------------
    def encode(self, texts: Union[str, List[str]]) -> np.ndarray:
        if isinstance(texts, str):
            texts = [texts]

        cleaned_texts = [self._preprocess(t) for t in texts]

        embeddings = self.model.encode(
            cleaned_texts,
            convert_to_numpy=True,
            show_progress_bar=False
        )

        return np.array(embeddings)

    # -----------------------------
    # Similarity Between Two Texts
    # -----------------------------
    def compute_similarity_score(self, text1: str, text2: str) -> float:

        text1, text2 = self._translate_if_needed(text1, text2)

        text1 = self._preprocess(text1)
        text2 = self._preprocess(text2)

        if not text1 or not text2:
            return 0.0

        embeddings = self.encode([text1, text2])

        score = cosine_similarity(
            embeddings[0:1],
            embeddings[1:2]
        )[0][0]

        return float(max(0.0, min(1.0, score)))


    # -----------------------------
    # Rank Multiple Candidates
    # -----------------------------
    def _translate_if_needed(self, text1: str, text2: str):
        try:
            lang1 = detect(text1)
            lang2 = detect(text2)

            if lang1 != lang2:
                text1 = GoogleTranslator(
                    source=lang1,
                    target=lang2
                ).translate(text1)

        except Exception:
            pass

        return text1, text2

    def rank_candidate_reports(self, query: str, candidates: List[str], top_k: int = 5):
        if not candidates:
            return []

        texts = [query] + candidates
        embeddings = self.encode(texts)

        query_emb = embeddings[0:1]
        candidate_embs = embeddings[1:]

        scores = cosine_similarity(query_emb, candidate_embs)[0]

        results = [
            {
                "candidate": candidates[i],
                "score": float(max(0.0, min(1.0, scores[i])))
            }
            for i in range(len(candidates))
        ]

        results.sort(key=lambda x: x["score"], reverse=True)

        return results[:top_k]
