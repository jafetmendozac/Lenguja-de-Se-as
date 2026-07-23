"""
Data augmentation en el espacio de landmarks (no de imágenes).

Genera copias sintéticas de un vector de features (63,) ya normalizado por
FeatureExtractor, aplicando pequeñas perturbaciones geométricas que simulan
la variabilidad natural de cómo una persona real ejecuta la misma seña:

  - Ruido gaussiano   → simula imprecisión de detección de MediaPipe frame a frame.
  - Jitter de escala  → simula variación de "tensión" de la mano (dedos más o
                        menos flexionados) entre repeticiones de la misma seña.
  - Jitter de rotación (ángulo PEQUEÑO) → simula que la muñeca no se sostiene
                        exactamente en el mismo ángulo cada vez.

IMPORTANTE — por qué la rotación es limitada a ángulos pequeños:
FeatureExtractor normaliza traslación y escala, pero DELIBERADAMENTE NO
normaliza rotación (ver su docstring: "distintas señas tienen distinta
orientación"). Si aquí aplicáramos rotaciones grandes o sin límite,
estaríamos enseñándole al modelo una invariancia a la rotación que contradice
ese diseño, y podríamos hacer que dos letras que se diferencian por
orientación se vuelvan indistinguibles. Por eso el ángulo se limita a un
rango pequeño (±15° por defecto), consistente con la variabilidad natural de
sostener la mano al capturar el dataset — no con una invariancia real a la
rotación.

Se aplica SOLO sobre el conjunto de entrenamiento, después del split
train/test, para no filtrar información del test set (data leakage).
"""

import numpy as np

N_LANDMARKS = 21
N_COORDS    = 3


def _rotate_xy(points: np.ndarray, angle_deg: float) -> np.ndarray:
    """Rota los puntos (N,3) en el plano XY alrededor del origen (muñeca)."""
    theta       = np.radians(angle_deg)
    cos_t, sin_t = np.cos(theta), np.sin(theta)
    rot         = np.array([[cos_t, -sin_t], [sin_t, cos_t]])
    rotated     = points.copy()
    rotated[:, :2] = points[:, :2] @ rot.T
    return rotated


def augment_vector(
    vector: np.ndarray,
    rng: np.random.Generator,
    max_rotation_deg: float = 15.0,
    scale_jitter: float = 0.08,
    noise_std: float = 0.015,
) -> np.ndarray:
    """
    Genera UNA variante sintética de un vector de features de 63 valores.

    Args:
        vector:            Vector normalizado (63,) producido por FeatureExtractor.
        rng:                Generador de números aleatorios (para reproducibilidad).
        max_rotation_deg:   Ángulo máximo de rotación en cualquier dirección (±).
        scale_jitter:       Fracción máxima de variación de escala (±).
        noise_std:          Desviación estándar del ruido gaussiano añadido.

    Returns:
        Vector (63,) aumentado.
    """
    points = vector.reshape(N_LANDMARKS, N_COORDS).copy()

    # 1. Rotación pequeña en el plano de la imagen
    angle  = rng.uniform(-max_rotation_deg, max_rotation_deg)
    points = _rotate_xy(points, angle)

    # 2. Jitter de escala
    scale   = 1.0 + rng.uniform(-scale_jitter, scale_jitter)
    points *= scale

    # 3. Ruido gaussiano por punto
    points += rng.normal(0, noise_std, size=points.shape)

    return points.flatten().astype(np.float32)


def augment_dataset(
    X: np.ndarray,
    y: np.ndarray,
    n_variants: int = 3,
    seed: int = 42,
    **augment_kwargs,
) -> tuple[np.ndarray, np.ndarray]:
    """
    Aumenta un dataset completo generando `n_variants` copias sintéticas de
    cada muestra original, y las concatena con los datos originales.

    Args:
        X:            Features originales, forma (N, 63).
        y:            Etiquetas originales, forma (N,).
        n_variants:   Cuántas copias sintéticas generar por muestra original.
        seed:         Semilla para reproducibilidad.

    Returns:
        (X_aug, y_aug) — incluye las muestras originales + las sintéticas.
    """
    rng = np.random.default_rng(seed)

    aug_X = [X]
    aug_y = [y]

    for _ in range(n_variants):
        variants = np.array([augment_vector(v, rng, **augment_kwargs) for v in X])
        aug_X.append(variants)
        aug_y.append(y.copy())

    return np.vstack(aug_X), np.concatenate(aug_y)