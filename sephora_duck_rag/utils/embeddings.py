import logging

from sentence_transformers import SentenceTransformer

from sephora_duck_rag.utils.settings import get_settings

settings = get_settings()
logger = logging.getLogger(settings.logger_name)

model_embedding = SentenceTransformer(
    settings.transformer_embed_model, device=settings.transformer_device
)


def embed_text(text):
    return model_embedding.encode(text).tolist()
