# Transcriptor en tiempo real

App de escritorio (Windows) que graba el audio de la PC (loopback WASAPI: todo lo que suena por parlantes/audífonos) y/o el micrófono, y lo transcribe a texto en vivo con Whisper local (faster-whisper, CPU int8). No usa servicios en la nube.

## Archivos

- `transcriptor.py`: todo el código. `Engine` (captura + transcripción + guardado, sin interfaz) y `run_gui()` (Tkinter).
- `iniciar.bat`: abre la app con el Python del venv, sin consola.
- `transcripciones/`: salida `.txt`, un archivo por sesión: `transcripcion_AAAA-MM-DD_HH-MM-SS.txt`. No se sube a git (contenido personal).
- `config.json`: últimas opciones elegidas (fuentes, idioma, calidad). Local, no se sube.
- Repositorio: https://github.com/avegac1996/text_gt (rama `main`).
- `requirements.txt`: dependencias.

## Entorno

- Python **3.12** en `.venv` (creado con `uv`). El Python 3.15 del sistema no sirve: `av` y `onnxruntime` (dependencias de faster-whisper) no tienen wheels para 3.15.
- Reinstalar: `python -m uv venv --python 3.12 .venv` y `python -m uv pip install --python .venv\Scripts\python.exe -r requirements.txt`.
- Sin GPU NVIDIA: el modelo corre en CPU. `small` es el valor por defecto; `base`/`tiny` si va lento.

## Comportamiento que hay que mantener

- Botones **Play**, **Stop** y **Guardar**.
- **Stop siempre guarda** el `.txt` al terminar (después de transcribir lo pendiente).
- **Guardar** abre el diálogo "Guardar como" (por defecto en `transcripciones/`). La ruta elegida queda para la sesión: Stop y el cierre de la ventana guardan ahí. Play nuevo vuelve a la ruta por defecto. Guardar está deshabilitado (gris) mientras no hay texto.
- Toda acción de guardar tiene que dar aviso visible: hoy es una franja verde con "Abrir archivo" / "Abrir carpeta". La línea de estado sola no basta (el usuario reportó que "Guardar no funcionaba" por eso).
- **Nuevo** deja una transcripción en blanco. Si está grabando, pregunta, detiene, guarda y vuelve a grabar en un archivo nuevo. Si está detenido, limpia (la transcripción ya se guardó con Stop; si no se guardó, pregunta antes de descartar). Deshabilitado si no hay nada que limpiar.
- Atajos: F5 Play/Stop, Ctrl+S Guardar, Ctrl+N Nuevo. Medidor de volumen por fuente, cronómetro, contador de palabras y fragmentos pendientes.
- Textos de la interfaz en español con tuteo ("presiona", "elige"), no voseo.
- Al cerrar la ventana grabando, pregunta, detiene y guarda.
- Formato de cada línea: `[HH:MM:SS] [PC|Mic] texto`.

## Cómo funciona

- Cada fuente es un `Capture` con stream en modo callback → cola → hilo segmentador que corta frases por silencio (`SILENCE_RMS`, `SILENCE_TO_CUT`, `MAX_CHUNK`). El loopback no entrega datos cuando no suena nada, por eso el segmentador también corta por tiempo sin datos.
- Un único hilo transcribe los fragmentos de todas las fuentes (`vad_filter=True`, `beam_size=1`, prompt con el último texto de la misma fuente).
- Tkinter solo se toca desde el hilo principal: los hilos mandan eventos por `ui_q` y `pump()` los procesa cada 100 ms.
