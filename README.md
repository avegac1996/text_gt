# Transcriptor

Aplicación de escritorio para Windows que graba el audio de la PC (todo lo que suena en parlantes o audífonos: reuniones, videos, llamadas) y/o el micrófono, y lo pasa a texto en tiempo real. La transcripción se hace en la propia PC con Whisper (faster-whisper); el audio no se envía a internet.

## Uso

1. Doble clic en `iniciar.bat`.
2. Marca **Audio de la PC**, **Micrófono** o los dos.
3. **▶ Play** (o F5) para empezar. Las barras junto a cada fuente muestran que está llegando sonido.
4. **■ Stop** (o F5) para terminar: se guarda solo un `.txt` en `transcripciones/`.
5. **💾 Guardar** (o Ctrl+S) para guardar cuando quieras, eligiendo nombre y carpeta.
6. **＋ Nuevo** (o Ctrl+N) para empezar una transcripción en blanco. Si está grabando, guarda la actual y sigue grabando en un archivo nuevo.

Cada línea del `.txt` queda así: `[10:42:05] [PC] texto transcrito`.

**Calidad:** "Equilibrado (small)" es el valor por defecto. Si el texto llega con mucho atraso, usa "Rápido (base)". La primera vez que usas cada calidad se descarga el modelo.

## Instalación

Requiere Python 3.12 (las dependencias no tienen versión para 3.15).

```powershell
python -m pip install --user uv
python -m uv venv --python 3.12 .venv
python -m uv pip install --python .venv\Scripts\python.exe -r requirements.txt
```
