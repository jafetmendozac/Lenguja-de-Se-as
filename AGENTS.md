# AGENTS.md - Guía Rápida para Agentes

Este documento resume los puntos clave y las convenciones del proyecto para ayudar a los agentes a trabajar de forma eficiente y evitar errores comunes.

## 1. Objetivo Principal y Alcance

*   **Objetivo**: Reconocimiento de Lengua de Señas Peruana (LSP) en tiempo real.
*   **Dataset**: Se utiliza un dataset propio de LSP; no hay dataset público masivo. Las señas deben ser capturadas por el usuario.
*   **Señas v1.0**: "Hola", "Gracias", "Sí", "No", "Ayuda".

## 2. Entorno y Plataforma

*   **Sistema**: macOS 14+ (Sonoma / Sequoia)
*   **Hardware**: Apple Silicon M2 — 8 GB RAM
*   **Python**: 3.11+
*   **Entorno Virtual**: Se recomienda usar `venv/`.

## 3. Arquitectura y Decisiones Técnicas Clave

*   **Pipeline**: `Webcam` → `HandDetector` → `FeatureExtractor` → `SignPredictor` → (`TTS` | `Display`).
*   **Detección de Manos**:
    *   MediaPipe HandLandmarker (Tasks API, **no** `mp.solutions`).
    *   Modelo: `models/hand_landmarker.task` (7.5 MB, optimizado ARM).
    *   Modo: `VIDEO` para frames en tiempo real.
*   **Clasificación de Señas**:
    *   Modelo: Random Forest (scikit-learn). No se usan CNNs para v1.0.
    *   Razones: Alta precisión con landmarks normalizados, robusto a varianza de posición, `predict_proba()` para confianza.
*   **Feature Engineering**:
    *   Normalización de landmarks relativa a la muñeca.
    *   Escalado por la distancia máxima de la mano.
    *   Vector final: 63 features (21 puntos × x, y, z normalizados).
*   **Captura de Video**: OpenCV en un hilo separado para mejorar el FPS.
*   **Text-to-Speech (TTS)**:
    *   `pyttsx3` (offline, baja latencia).
    *   Voz preferida: **Paulina** (es-MX).
    *   Cooldown de 3 segundos por seña para evitar repeticiones.
*   **Optimización**:
    *   **Frame skipping**: `DETECTION_SKIP_FRAMES` en `config/settings.py` (actualmente 1).
    *   **Landmark delta**: `LANDMARK_CHANGE_THRESHOLD` en `config/settings.py` para evitar llamadas al modelo con manos quietas.
    *   **Confidence smoothing**: `CONFIDENCE_SMOOTH_WINDOW` en `config/settings.py` para estabilidad en el display.

## 4. Archivos Importantes

*   **Configuración Global**: `config/settings.py` (parámetros como `CLASSES`, `PREDICTION_THRESHOLD`, `MODEL_PATH`).
*   **Modelo Entrenado**: `models/sign_classifier.pkl`.
*   **Dataset de Landmarks**: `data/processed/landmarks.csv`.
*   **Punto de Entrada del Sistema**: `main.py`.

## 5. Comandos Esenciales

*   **Instalar Dependencias**: `pip install -r requirements.txt`
*   **Capturar Dataset**: `python scripts/collect_data.py --class <seña> --samples <cantidad>`
    *   *Nota*: Repetir para cada una de las 5 señas.
*   **Entrenar Modelo**: `python scripts/train_model.py`
*   **Evaluar Modelo**: `python scripts/evaluate_model.py`
*   **Ejecutar Sistema en Tiempo Real**: `python main.py`
    *   Flags útiles: `--no-tts` para deshabilitar la voz, `--camera <index>` para seleccionar cámara.

## 6. Convenciones del Proyecto

*   **Estilo de Código**: PEP 8, máximo 100 caracteres por línea.
*   **Nomenclatura**:
    *   Clases: `PascalCase`
    *   Funciones/Variables: `snake_case`
    *   Constantes: `UPPER_SNAKE_CASE` (en `config/settings.py`)
    *   Archivos: `snake_case`
*   **Commits**: `[ETAPA-N] descripción breve`

## 7. Estado Actual

*   **v1.0 COMPLETA**. El sistema está funcional, pero requiere la captura de un dataset local de LSP y el entrenamiento del modelo para su uso.
