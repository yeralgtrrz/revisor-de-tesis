import logging
from functools import lru_cache
from pathlib import Path, PureWindowsPath
from threading import Lock, Thread
from typing import Literal
from uuid import uuid4
import webbrowser

from fastapi import BackgroundTasks, FastAPI, HTTPException, UploadFile
from fastapi.responses import FileResponse, PlainTextResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, ConfigDict
from starlette.middleware.trustedhost import TrustedHostMiddleware
import uvicorn

from .pipeline.clasificador.modelo import Clasificador
from .pipeline.informes.markdown import generar_markdown
from .pipeline.juez.asistente import Asistente, PreguntaAsistente, RespuestaAsistente
from .pipeline.parser.documentos import ErrorDocumento, extraer_documento
from .pipeline.reglas.estructura import Informe, SECCIONES, revisar_estructura


HOST = "127.0.0.1"
PUERTO = 8000
MAX_ARCHIVO = 25 * 1024**2
BACKEND = Path(__file__).resolve().parent
WEB = BACKEND.parent / "frontend"
MODELOS = BACKEND / "models"
VERSION = "0.1.0"
logger = logging.getLogger(__name__)

app = FastAPI(title="Revisor de tesis", version=VERSION)
asistente = Asistente(MODELOS)
app.add_middleware(TrustedHostMiddleware, allowed_hosts=[HOST, "localhost"])
app.mount("/static", StaticFiles(directory=WEB), name="static")


class Revision(BaseModel):
    model_config = ConfigDict(frozen=True)

    id: str
    nombre: str
    tamano: int = 0
    estado: Literal["procesando", "completada", "error"] = "procesando"
    etapa: int = 1
    informe: Informe | None = None
    error: str | None = None


_candado = Lock()
_revision: Revision | None = None


@app.get("/", include_in_schema=False)
def inicio():
    return FileResponse(WEB / "index.html")


@app.get("/api/configuracion")
def configuracion():
    return {"secciones": list(SECCIONES), "version": VERSION, "modelo_disponible": asistente.ruta_modelo is not None}


@app.post("/api/revisiones", status_code=202)
def crear_revision(archivo: UploadFile, tareas: BackgroundTasks) -> Revision:
    global _revision

    nombre = " ".join(PureWindowsPath(archivo.filename or "").name.split())
    extension = Path(nombre).suffix.lower()
    if extension not in {".pdf", ".docx"}:
        raise HTTPException(415, "Selecciona un documento PDF o Word (.docx).")
    if archivo.size is not None and archivo.size > MAX_ARCHIVO:
        raise HTTPException(413, "El documento supera el límite de 25 MB.")

    with _candado:
        if _revision is not None and _revision.estado == "procesando":
            raise HTTPException(409, "Hay una revisión en curso. Espera a que termine.")
        contenido = archivo.file.read(MAX_ARCHIVO + 1)
        if len(contenido) > MAX_ARCHIVO:
            raise HTTPException(413, "El documento supera el límite de 25 MB.")
        if not contenido:
            raise HTTPException(400, "El archivo está vacío.")
        revision = Revision(id=uuid4().hex, nombre=nombre, tamano=len(contenido))
        _revision = revision

    tareas.add_task(_procesar, contenido, extension)
    return revision


@app.get("/api/revisiones/{identificador}")
def consultar_revision(identificador: str) -> Revision:
    with _candado:
        revision = _revision
    if revision is None or revision.id != identificador:
        raise HTTPException(404, "La revisión ya no está disponible. Sube el documento de nuevo.")
    return revision


@app.get("/api/revisiones/{identificador}/informe")
def descargar_informe(identificador: str) -> PlainTextResponse:
    revision = consultar_revision(identificador)
    if revision.informe is None:
        raise HTTPException(409, "El informe aún no está disponible.")
    return PlainTextResponse(
        generar_markdown(revision.nombre, revision.informe),
        media_type="text/markdown",
        headers={"Content-Disposition": 'attachment; filename="informe-revision.md"', "Cache-Control": "no-store"},
    )


@app.post("/api/revisiones/{identificador}/asistente", response_model=RespuestaAsistente)
def consultar_asistente(identificador: str, pregunta: PreguntaAsistente) -> RespuestaAsistente:
    revision = consultar_revision(identificador)
    if revision.informe is None:
        raise HTTPException(409, "Termina la revisión del documento antes de consultar al asistente.")
    return asistente.responder(pregunta, revision.informe)


def _actualizar_revision(**cambios):
    global _revision
    with _candado:
        if _revision is not None:
            _revision = _revision.model_copy(update=cambios)


@lru_cache(maxsize=1)
def _cargar_clasificador() -> Clasificador | None:
    ruta = MODELOS / "clasificador" / "modelo.json.gz"
    try:
        return Clasificador.cargar(ruta)
    except FileNotFoundError:
        return None
    except (OSError, ValueError, KeyError, TypeError, EOFError):
        logger.warning("No se pudo cargar el clasificador de secciones", exc_info=True)
        return None


def _procesar(contenido: bytes, extension: str):
    try:
        _actualizar_revision(etapa=2)
        documento = extraer_documento(contenido, extension)
        _actualizar_revision(etapa=3)
        clasificador = _cargar_clasificador()
        informe = revisar_estructura(documento, clasificador.clasificar if clasificador else None)
        _actualizar_revision(estado="completada", etapa=4, informe=informe)
    except ErrorDocumento as error:
        _actualizar_revision(estado="error", error=str(error))
    except Exception:
        logger.exception("Error durante la revisión del documento")
        _actualizar_revision(estado="error", error="Ocurrió un error al revisar el documento. Inténtalo de nuevo.")


class ServidorLocal(uvicorn.Server):
    async def startup(self, sockets=None):
        await super().startup(sockets)
        if self.started:
            Thread(target=webbrowser.open, args=(f"http://{HOST}:{PUERTO}",), daemon=True).start()


def ejecutar():
    ServidorLocal(uvicorn.Config(app, host=HOST, port=PUERTO)).run()


if __name__ == "__main__":
    ejecutar()
