from ai.image_engine import ImageEngine

engine = ImageEngine()

score = engine.compute_image_similarity(
    "wallet1.jpg",
    "wallet2.jpg"
)

print("Similarity:", score)
