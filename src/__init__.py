"""Core NLP, retrieval, and unified loader package for Chatbot UNAP."""

from .modelos_pln import (
    BASE_DIR,
    STOPWORDS_ES,
    TORCH_AVAILABLE,
    ClasificadorCNNBiLSTMAtencion,
    MotorChatbotLigero,
    MotorChatbotSemanticoUNA,
    ResultadoChatbot,
    VocabularioTexto,
    cargar_sistema_chatbot,
    comparar_modelos_consulta,
    construir_pipeline_tfidf_mlp,
    detectar_soporte_gpu_beto,
    limpiar_texto_pln,
    obtener_dispositivo_cuda,
)

__all__ = [
    "BASE_DIR",
    "STOPWORDS_ES",
    "TORCH_AVAILABLE",
    "ClasificadorCNNBiLSTMAtencion",
    "MotorChatbotLigero",
    "MotorChatbotSemanticoUNA",
    "ResultadoChatbot",
    "VocabularioTexto",
    "cargar_sistema_chatbot",
    "comparar_modelos_consulta",
    "construir_pipeline_tfidf_mlp",
    "detectar_soporte_gpu_beto",
    "limpiar_texto_pln",
    "obtener_dispositivo_cuda",
]
