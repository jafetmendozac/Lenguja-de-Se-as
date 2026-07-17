"""
Preprocesamiento de iluminación para las imágenes de entrada a MediaPipe.

Aplica CLAHE (Contrast Limited Adaptive Histogram Equalization) sobre el canal
de luminancia (L) en espacio de color LAB. A diferencia de una ecualización de
histograma global, CLAHE trabaja por regiones locales del frame, lo que evita
sobre-amplificar el ruido en zonas ya bien iluminadas mientras sí realza el
contraste en zonas oscuras o con sombras — el caso típico de una webcam casera
con luz lateral o insuficiente.

IMPORTANTE: esta normalización se aplica en el MISMO punto tanto al extraer
landmarks del dataset (scripts/extract_landmarks.py) como en el reconocimiento
en vivo (main.py). Si solo se aplicara en uno de los dos, el modelo entrenaría
con una distribución de iluminación distinta a la que ve en producción.
"""

import cv2
import numpy as np

_CLAHE_CLIP_LIMIT = 2.0
_CLAHE_TILE_GRID   = (8, 8)

_clahe = cv2.createCLAHE(clipLimit=_CLAHE_CLIP_LIMIT, tileGridSize=_CLAHE_TILE_GRID)


def normalize_illumination(frame_bgr: np.ndarray) -> np.ndarray:
    """
    Normaliza la iluminación de un frame BGR aplicando CLAHE sobre el canal L
    (luminancia) en espacio LAB, preservando los canales de color (a, b).

    Args:
        frame_bgr: Frame en formato BGR (salida de OpenCV / cv2.imread).

    Returns:
        Frame BGR con contraste local normalizado, mismas dimensiones y tipo
        que la entrada.
    """
    lab       = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2LAB)
    l, a, b   = cv2.split(lab)
    l_eq      = _clahe.apply(l)
    lab_eq    = cv2.merge((l_eq, a, b))
    return cv2.cvtColor(lab_eq, cv2.COLOR_LAB2BGR)