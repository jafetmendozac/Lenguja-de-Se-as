# Migration

Migracion del flujo principal a Jupyter Notebook.

Contenido:

- `LSP_Recognition_Migration.ipynb`: notebook autocontenido para cargar landmarks, entrenar, evaluar y ejecutar inferencia en vivo con OpenCV.
- `data/landmarks.csv`: dataset procesado de landmarks. No se copiaron imagenes de `data/raw/`.

Uso recomendado:

```bash
python3 -m venv venv
source venv/bin/activate
pip install -r requirements.txt
pip install jupyterlab ipykernel ipywidgets
jupyter lab
```

Abre `Migration/LSP_Recognition_Migration.ipynb` desde JupyterLab local.

Notas:

- Las celdas de camara usan una ventana nativa de OpenCV.
- No ejecutes las celdas de camara con `Run All`; ejecutalas manualmente.
- El modelo de MediaPipe se lee desde `../models/hand_landmarker.task`.
- El modelo entrenado existente se puede cargar desde `../models/sign_classifier.pkl`.
