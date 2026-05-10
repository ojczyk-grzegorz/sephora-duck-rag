import logging

from sentence_transformers import SentenceTransformer

from utils.settings import get_settings

settings = get_settings()
logger = logging.getLogger(settings.logger_name)

model_embedding = SentenceTransformer("mixedbread-ai/mxbai-embed-large-v1", device="cpu")

def embed_text(text):
    return model_embedding.encode(text).tolist()