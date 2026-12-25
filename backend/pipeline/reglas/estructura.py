import re
from collections.abc import Callable
from unicodedata import normalize

from pydantic import BaseModel, Field

from ..parser.documentos import Documento


SECCIONES = {
    "Resumen": {"resumen", "resumen ejecutivo", "resumen de la investigacion", "abstract"},
    "Introducción": {"introduccion", "introduccion general"},
    "Objetivos": {"objetivos", "objetivo general", "objetivos de la investigacion", "objetivos del estudio"},
    "Metodología": {"metodologia", "materiales y metodos", "marco metodologico", "metodologia de la investigacion", "diseno metodologico"},
    "Resultados": {"resultados", "analisis de resultados", "resultados y discusion", "presentacion de resultados"},
    "Conclusiones": {"conclusion", "conclusiones", "conclusiones y recomendaciones"},
    "Referencias": {"bibliografia", "referencias", "referencias bibliograficas", "fuentes consultadas"},
}
PREFIJO = re.compile(r"^(?:capitulo\s+(?:\d+|[ivxlcdm]+)(?:\s*[:.–—-]\s*|\s+)|\d+(?:\.\d+)*[.)]?\s+|[ivxlcdm]+[.)]\s+)")
PALABRAS = re.compile(r"[^\W\d_]+(?:[-'’][^\W\d_]+)*")
SECCION_POR_TITULO = {titulo: seccion for seccion, titulos in SECCIONES.items() for titulo in titulos}


class Seccion(BaseModel):
    nombre: str
    detectada: bool


class Hallazgo(BaseModel):
    titulo: str
    detalle: str


class Informe(BaseModel):
    palabras: int
    secciones: list[Seccion]
    hallazgos: list[Hallazgo]
    orden: list[str] = Field(default_factory=list)
    paginas_sin_texto: int | None = None
    fragmentos: dict[str, str] = Field(default_factory=dict, exclude=True, repr=False)


def revisar_estructura(documento: Documento, clasificar: Callable[[str], str | None] | None = None) -> Informe:
    fragmentos: dict[str, str] = {}
    actual = None
    lineas = documento.texto.splitlines()
    encabezados = [SECCION_POR_TITULO.get(normalizar_titulo(linea)) if len(linea) <= 100 else None for linea in lineas]
    por_completar = set(SECCIONES).difference(encabezados)
    for linea, encabezado in zip(lineas, encabezados):
        if not encabezado and clasificar and por_completar:
            adicional = clasificar(linea)
            if adicional in por_completar:
                encabezado = adicional
                por_completar.remove(adicional)
        if encabezado:
            actual = encabezado
            fragmentos.setdefault(actual, "")
        elif actual and len(fragmentos[actual]) < 420:
            fragmentos[actual] = f"{fragmentos[actual]} {linea.strip()}".strip()[:420]

    secciones = [Seccion(nombre=nombre, detectada=nombre in fragmentos) for nombre in SECCIONES]
    hallazgos = [
        Hallazgo(
            titulo=f"Encabezado de {seccion.nombre.lower()} por verificar",
            detalle="Comprueba que la sección exista y que su encabezado sea reconocible en el documento.",
        )
        for seccion in secciones if not seccion.detectada
    ]
    if documento.paginas_sin_texto:
        hallazgos.insert(0, Hallazgo(
            titulo="Páginas sin texto seleccionable",
            detalle=f"Hay {documento.paginas_sin_texto} página(s) sin texto extraíble. Revisa si requieren OCR.",
        ))
    return Informe(
        palabras=sum(1 for _ in PALABRAS.finditer(documento.texto)),
        secciones=secciones,
        hallazgos=hallazgos,
        orden=list(fragmentos),
        paginas_sin_texto=documento.paginas_sin_texto,
        fragmentos=fragmentos,
    )


def normalizar_titulo(linea: str) -> str:
    return PREFIJO.sub("", normalizar_texto(linea)).strip(" .:–—-")


def normalizar_texto(texto: str) -> str:
    texto = " ".join(texto.casefold().split())
    return "".join(caracter for caracter in normalize("NFD", texto) if not "\u0300" <= caracter <= "\u036f")
