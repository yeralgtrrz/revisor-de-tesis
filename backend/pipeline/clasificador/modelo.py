import gzip
import json
import math
import re
from pathlib import Path
from typing import NamedTuple
from zlib import crc32

from ..reglas.estructura import SECCIONES, normalizar_titulo


CLASES = ("Otra", *SECCIONES)
DIMENSION = 32768
VERSION_MODELO = 1
PUNTOS_INDICE = re.compile(r"\.{2,}|…|\s{2,}\d+\s*$")
NUMERO = re.compile(r"\s*\d+\s*$")


def titulo_candidato(linea: str) -> str | None:
    linea = linea.strip()
    if not 3 <= len(linea) <= 100 or PUNTOS_INDICE.search(linea):
        return None
    titulo = normalizar_titulo(linea)
    if not titulo or not titulo[0].isalpha() or len(titulo.split()) > 11:
        return None
    if any(signo in titulo for signo in ";!?=|\\") or NUMERO.search(titulo):
        return None
    return titulo


def caracteristicas(titulo: str) -> list[int]:
    palabras = titulo.split()
    rasgos = [f"palabra:{palabra}" for palabra in palabras]
    rasgos.extend(f"par:{a} {b}" for a, b in zip(palabras, palabras[1:]))
    for palabra in palabras:
        borde = f"^{palabra}$"
        for n in (3, 4):
            rasgos.extend(borde[i:i + n] for i in range(len(borde) - n + 1))
    return sorted({crc32(rasgo.encode("utf-8")) % DIMENSION for rasgo in rasgos})


class Prediccion(NamedTuple):
    clase: int
    confianza: float


class Clasificador:
    def __init__(self, pesos: dict[int, list[float]], umbral: float):
        self.pesos = pesos
        self.umbral = umbral

    @classmethod
    def cargar(cls, ruta: Path):
        with gzip.open(ruta, "rt", encoding="utf-8") as archivo:
            datos = json.load(archivo)
        if datos["version"] != VERSION_MODELO or datos["clases"] != list(CLASES):
            raise ValueError("El archivo del clasificador tiene un formato incompatible.")
        pesos = {int(indice): vector for indice, vector in datos["pesos"].items()}
        if not 0 <= datos["umbral"] <= 1 or any(
            not 0 <= indice < DIMENSION or len(vector) != len(CLASES)
            for indice, vector in pesos.items()
        ):
            raise ValueError("El archivo del clasificador tiene parámetros inválidos.")
        return cls(pesos, datos["umbral"])

    def predecir(self, titulo: str) -> Prediccion:
        indices = caracteristicas(titulo)
        vectores = [self.pesos[indice] for indice in indices if indice in self.pesos]
        if not vectores:
            return Prediccion(0, 0.0)
        escala = 1 / math.sqrt(len(indices))
        puntuaciones = [sum(columna) * escala for columna in zip(*vectores)]
        indice = max(range(len(CLASES)), key=puntuaciones.__getitem__)
        maximo = puntuaciones[indice]
        confianza = 1 / sum(math.exp(puntuacion - maximo) for puntuacion in puntuaciones)
        return Prediccion(indice, confianza)

    def clasificar(self, linea: str) -> str | None:
        titulo = titulo_candidato(linea)
        if titulo is None or linea.rstrip().endswith((".", ",", ";")):
            return None
        prediccion = self.predecir(titulo)
        if prediccion.clase and prediccion.confianza >= self.umbral:
            return CLASES[prediccion.clase]
        return None
