from dataclasses import dataclass
from io import BytesIO
from zipfile import BadZipFile, ZipFile

from docx import Document
from docx.opc.exceptions import PackageNotFoundError
from lxml.etree import XMLSyntaxError
import pymupdf


class ErrorDocumento(ValueError):
    pass


@dataclass(frozen=True)
class Documento:
    texto: str
    paginas_sin_texto: int | None = None


def extraer_documento(contenido: bytes, extension: str) -> Documento:
    if extension == ".pdf":
        return _extraer_pdf(contenido)
    return _extraer_docx(contenido)


def _extraer_pdf(contenido: bytes) -> Documento:
    if b"%PDF-" not in contenido[:1024]:
        raise ErrorDocumento("El archivo no tiene un formato PDF válido.")

    try:
        with pymupdf.open(stream=contenido, filetype="pdf") as pdf:
            if pdf.needs_pass:
                raise ErrorDocumento("El PDF está protegido con contraseña. Sube una copia desbloqueada.")
            paginas = [pagina.get_text(sort=True).strip() for pagina in pdf]
    except (pymupdf.FileDataError, RuntimeError) as error:
        raise ErrorDocumento("No se pudo leer el PDF. Comprueba que se abra correctamente.") from error

    texto = "\n".join(paginas).strip()
    if not texto:
        raise ErrorDocumento("El PDF no tiene texto seleccionable. Si es escaneado, aplica OCR y vuelve a subirlo.")
    return Documento(texto, sum(not pagina for pagina in paginas))


def _extraer_docx(contenido: bytes) -> Documento:
    try:
        with ZipFile(BytesIO(contenido)) as paquete:
            if sum(miembro.file_size for miembro in paquete.infolist()) > 100 * 1024**2:
                raise ErrorDocumento("El DOCX ocupa demasiado espacio al descomprimirse.")
        documento = Document(BytesIO(contenido))
    except (BadZipFile, KeyError, PackageNotFoundError, XMLSyntaxError) as error:
        raise ErrorDocumento("No se pudo leer el DOCX. Comprueba que se abra correctamente en Word.") from error

    parrafos = [parrafo.text for parrafo in documento.paragraphs]
    celdas = [celda.text for tabla in documento.tables for fila in tabla.rows for celda in fila.cells]
    texto = "\n".join(parrafos + celdas).strip()
    if not texto:
        raise ErrorDocumento("El DOCX está vacío o contiene únicamente imágenes.")
    return Documento(texto)
