# Facial Recognition System

Restart-safe facial recognition app using OpenCV, Flask, and SQLite. The source of truth is now the SQLite database: users, samples, embeddings, recognition history, backups, and exports are persisted across restarts.

## What Was Fixed

- Old issue: users were stored separately from the trained OpenCV model and `labels.json`, so database rows, image folders, and model labels could drift apart.
- Fix: every registration writes metadata and a serialized NumPy embedding to SQLite in one transaction.
- Old issue: recognition only worked after manual retraining and could miss newly registered users.
- Fix: recognition loads embeddings directly from SQLite and refreshes the in-memory cache after registration, delete, import, or rebuild.
- Old issue: duplicate users and weak error handling made debugging difficult.
- Fix: registration checks for duplicate faces, logs failures/successes, and records recognition similarity, distance, threshold, and source.
- Old issue: storage had no backup/export flow.
- Fix: SQLite backup plus JSON export/import commands are included.

## Architecture

```text
.
|-- main.py
|-- web_app.py
|-- src/
|   |-- api/
|   |-- camera/
|   |   `-- webcam.py
|   |-- database/
|   |   |-- repository.py
|   |   `-- serialization.py
|   |-- models/
|   |   `-- domain.py
|   |-- recognition/
|   |   |-- detector.py
|   |   |-- embedding.py
|   |   `-- service.py
|   |-- ui/
|   |-- utils/
|   |   |-- logging.py
|   |   `-- names.py
|   `-- config.py
|-- static/
|-- templates/
|-- tests/
`-- data/
    |-- app.db
    |-- backups/
    |-- dataset/
    |-- exports/
    |-- logs/
    `-- outputs/
```

## Storage Choice

SQLite is the best fit for this scale because it is local, durable, transactional, easy to back up, and requires no server. Embeddings are serialized as NumPy `float32` arrays into BLOB columns using `np.save(..., allow_pickle=False)`, avoiding unsafe pickle storage.

For large deployments, move the same repository contract to PostgreSQL plus `pgvector`, Milvus, Qdrant, or FAISS.

## Database Schema

- `persons`: UUID, unique name, timestamps, soft delete marker.
- `face_samples`: UUID, person ID, sample image path, capture quality, timestamp.
- `face_embeddings`: UUID, person ID, sample ID, embedding BLOB, dimension, model name, quality, timestamp.
- `recognition_events`: UUID, source, matched person, similarity, distance, threshold, image/output paths, timestamp.

If an older database is detected, it is archived to `data/backups/legacy_app_*.db` and a new embedding schema is created. If Windows has the legacy database locked, the app safely uses `data/app_embeddings.db` instead of crashing. Existing sample images remain in `data/dataset/`; run `python main.py train` once to import them as persisted embeddings.

## Setup

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
pip install -r requirements-dev.txt
```

If PowerShell blocks activation:

```powershell
Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass
.\.venv\Scripts\Activate.ps1
```

## CLI Usage

```powershell
python main.py init-db
python main.py collect --name alice --samples 25
python main.py recognize --threshold 0.74
python main.py recognize-image --image path\to\photo.jpg
python main.py list-people
python main.py history --limit 20
python main.py backup-db
python main.py export-db
```

Management commands:

```powershell
python main.py rename-person --id PERSON_UUID --name new_name
python main.py delete-person --id PERSON_UUID
python main.py import-db --input data\exports\faces.json
```

## Web App

```powershell
python web_app.py
```

Open `http://127.0.0.1:5000`.

The UI supports camera start, sample capture, 25-sample burst enrollment, recognition, delete user, backup, export, people list, and history.

## Recognition Pipeline

The default backend uses OpenCV Haar detection, CLAHE lighting normalization, and a deterministic LBP/HOG/intensity descriptor. This keeps the project easy to install on Windows and makes embeddings durable without heavy native dependencies.

Recommended thresholds:

- `0.80` to `0.88`: stricter, fewer false positives.
- `0.70` to `0.78`: balanced for controlled lighting.
- Below `0.70`: permissive, higher false-positive risk.

For production accuracy, replace `OpenCVEmbeddingExtractor` with InsightFace or DeepFace/ArcFace embeddings. The persistence layer already stores arbitrary vector dimensions and model names.

## Logging

Logs are written to:

```text
data\logs\app.log
```

Logged events include database initialization, legacy database archival, registration success/failure, embedding loads, recognition matches, backups, exports, imports, and camera failures.

## Tests

```powershell
pytest
```

Current tests cover embedding serialization, database save/load after restart, soft deletes, matching, and unknown-face threshold behavior.

## Performance Notes

- Embeddings are cached in memory and reloaded after mutations.
- Matching aggregates the top samples per person to reduce one bad sample dominating results.
- For hundreds of users, SQLite plus NumPy scanning is fine.
- For thousands or millions of embeddings, add FAISS, `pgvector`, Qdrant, or Milvus.
- For webcam speed, process every Nth frame or move recognition to a worker thread.

## Security Notes

- Face embeddings are biometric data. Restrict filesystem access to `data/app.db`.
- Encrypt backups/exports before sharing or storing off-machine.
- Do not use this demo as a security gate without liveness detection and a stronger embedding model.
- Add authentication before exposing the Flask app outside localhost.
- Consider database encryption such as SQLCipher for sensitive deployments.

## Future Improvements

- InsightFace ArcFace backend with GPU support.
- Liveness checks such as blink/head-pose challenge.
- Attendance/reporting module.
- REST API authentication.
- Vector index backend for large datasets.
- Per-user threshold calibration and validation reports.
