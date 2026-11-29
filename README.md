# nimbus-ml

Image pipeline for **Nimbus Pro**. Listens on `nimbus/ml/+/request`, downloads the photo from the backend,
and publishes the result to `nimbus/ai/{gw}/inference` (see [docs/CONTRACT.md](docs/CONTRACT.md)).

1. **Cloud Analyzer (OpenCV, criterion 7.1)** – `nimbus_ml/cloud.py`. HSV segmentation of the *Sky ROI*
   (top half of the frame): blue sky / cloud / dark rain cloud → `cloud_cover_pct`, `dark_cloud_pct`,
   `sky_brightness`, `darkening_rate`. Label (clear, cloudy, rain_cloud, night) + `rain_probability` come from an
   **RBF-SVM** on 50 colour/texture features (`features.py`) trained on the public CCSN dataset
   (`train_cloud.py`, model in `nimbus_ml/models/`). Held-out accuracy 65 % vs 28 % for the v1 HSV rule.
   Draws an annotated image (cloud = light blue, rain cloud = red) and uploads it back to the backend.
2. **AI Service (Google Gemini, criterion 7.2)** – `nimbus_ml/ai.py`. Sends the annotated image + CV result +
   sensor summary, forces structured JSON (`rain_risk`, `eta_minutes`, `action`, `laundry_visible`,
   `reason_th`, `line_message_th`). Called only when rule risk ≥ 40 or every 10 min; falls back to the
   next model in `GEMINI_MODEL` and finally to rules only.
3. The backend Decision Engine mixes it in (`0.7 × rule + 0.3 × AI`) and drives the roof + LINE (criterion 8).

Runs as the `ml` service of `nimbus-backend/docker-compose.yml`.

## Evaluation (criterion 9)

```bash
# CCSN: https://huggingface.co/datasets/aduuuuuu/CCSN (MIT) -> dataset_raw/ccsn.parquet
python prepare_ccsn.py dataset_raw/ccsn.parquet dataset --per-class 30 --seed 42   # held-out test set
python train_cloud.py dataset_raw/ccsn.parquet --test dataset --per-class 450        # SVM (excludes test)
python bench.py dataset --sky 1.0 --rule      # v1 HSV rule baseline
python bench.py dataset --sky 1.0 --ai 20     # v2 SVM + Gemini
```

```bash
pip install -r requirements.txt
# dataset/clear/*.jpg  dataset/cloudy/*.jpg  dataset/rain_cloud/*.jpg  (night/ optional)
python bench.py dataset --runs 5 --out eval_out          # accuracy, confusion matrix, ms/img, FPS
GEMINI_API_KEY=... python bench.py dataset --ai 10        # + Gemini latency / answers on 10 images
```
`eval_out/correct/` and `eval_out/wrong/` hold annotated success / failure cases for the slides.
