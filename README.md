# ID Tracker (MVP local)

MVP para entrenar perfiles con textos y luego predecir quien pudo escribir un tweet.
Funciona 100% local y deja listo el camino para desplegar en web privada.

## Requisitos

- Python 3.10+

## Instalacion

```bash
python -m venv .venv
.\.venv\Scripts\activate
pip install -r requirements.txt
```

## Ejecutar

```bash
uvicorn backend.main:app --reload
```

Luego abre `http://127.0.0.1:8000` en el navegador.

## Formatos soportados

- Texto plano: un mensaje por linea. El archivo completo se asocia al perfil indicado.
- WhatsApp: export en `.txt` (formato tipico con `fecha, hora - Nombre: mensaje`).
  - Si indicas un autor, solo usa sus mensajes.
  - Si dejas autor en blanco, crea perfiles automaticos por nombre encontrado.

## Notas

- El modelo se entrena con n-gramas de caracteres, un baseline efectivo para autoria.
- Usa datos solo con consentimiento explicito.

## Endpoints principales

- `POST /api/data/upload` (multipart): `file`, `profile`, `format`, `author`
- `POST /api/train`
- `POST /api/predict` (JSON): `{ "text": "...", "top_k": 3 }`
