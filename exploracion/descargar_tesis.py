#!/usr/bin/env python3
"""Descarga tesis de la Carrera de Informática (UMSA) desde repositorio.umsa.bo.

Ejemplos desde la raíz del proyecto
    python exploracion/descargar_tesis.py --simular
    python exploracion/descargar_tesis.py
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import re
import shutil
import sys
import tarfile
import time
import unicodedata
import urllib.error
import urllib.request
from datetime import datetime
from pathlib import Path

REST = "https://repositorio.umsa.bo/rest"
COLECCION = "6ef88a79-3c56-46fd-a02a-26fcd9f51dca"
AGENTE = "RevisorTesis/0.1 (descarga academica)"
TAMANO_PAGINA = 100
REINTENTOS = 3
TIMEOUT = 120
GB = 1024 ** 3
RESERVA_LIBRE = 2 * GB
CAMPOS = [
    "estado",
    "codigo",
    "titulo",
    "autores",
    "asesor",
    "anio",
    "programa",
    "grado",
    "handle",
    "archivo",
    "bytes",
    "sha256",
    "url",
]
INVALIDOS = re.compile(r'[<>:"/\\|?*\x00-\x1f]')


class Omitida(Exception):
    pass


def configurar_consola():
    for flujo in (sys.stdout, sys.stderr):
        try:
            flujo.reconfigure(encoding="utf-8", errors="replace")
        except AttributeError:
            pass


def ahora():
    return datetime.now().strftime("%Y-%m-%d %H:%M:%S")


class Registro:
    def __init__(self, ruta):
        self.ruta = ruta

    def __call__(self, mensaje):
        print(mensaje, flush=True)
        with self.ruta.open("a", encoding="utf-8") as archivo:
            archivo.write(f"[{ahora()}] {mensaje}\n")


def _solicitud(url, aceptar="application/json"):
    return urllib.request.Request(
        url, headers={"User-Agent": AGENTE, "Accept": aceptar}
    )


def con_reintentos(funcion, descripcion, espera=2.0):
    ultimo = None
    for intento in range(1, REINTENTOS + 1):
        try:
            return funcion()
        except Omitida:
            raise
        except urllib.error.HTTPError as error:
            if error.code in (401, 403, 404):
                raise Omitida(f"HTTP {error.code}") from error
            ultimo = error
        except Exception as error:
            ultimo = error
        if intento < REINTENTOS:
            time.sleep(espera * intento)
    raise ultimo if ultimo is not None else RuntimeError(descripcion)


def obtener_json(url):
    def intento():
        with urllib.request.urlopen(_solicitud(url), timeout=TIMEOUT) as respuesta:
            return json.loads(respuesta.read().decode("utf-8"))

    return con_reintentos(intento, url)


def leer_items(registro):
    items = []
    offset = 0
    while True:
        url = (
            f"{REST}/collections/{COLECCION}/items"
            f"?expand=metadata,bitstreams&limit={TAMANO_PAGINA}&offset={offset}"
        )
        pagina = obtener_json(url)
        if not pagina:
            break
        items.extend(pagina)
        offset += len(pagina)
        registro(f"  metadatos: {offset} ítems leídos")
        if len(pagina) < TAMANO_PAGINA:
            break
        time.sleep(0.5)
    return items


def valores(item, clave):
    return [
        dato.get("value", "")
        for dato in item.get("metadata", [])
        if dato.get("key") == clave and dato.get("value")
    ]


def primer(item, clave, defecto=""):
    datos = valores(item, clave)
    return datos[0] if datos else defecto


def anio(item):
    coincidencia = re.match(r"(\d{4})", primer(item, "dc.date.issued"))
    return int(coincidencia.group(1)) if coincidencia else 0


def pdf_principal(item):
    candidatos = []
    for flujo in item.get("bitstreams", []):
        nombre = (flujo.get("name") or "").lower()
        if flujo.get("mimeType") == "application/pdf" and nombre.endswith(".pdf"):
            candidatos.append(flujo)
    if not candidatos:
        return None
    return max(candidatos, key=lambda flujo: flujo.get("sizeBytes") or 0)


def limpiar(texto, limite=110):
    texto = unicodedata.normalize("NFC", texto or "")
    texto = INVALIDOS.sub(" ", texto)
    texto = re.sub(r"\s+", " ", texto).strip(" .")
    if len(texto) > limite:
        texto = texto[:limite].rsplit(" ", 1)[0].rstrip(" .")
    return texto


def codigo_de(flujo):
    return limpiar(Path(flujo.get("name") or "").stem, 40) or "TESIS"


def planificar(items, cantidad):
    candidatos = []
    vistos = set()
    titulos = set()
    for indice, item in enumerate(items):
        if item.get("withdrawn") == "true" or item.get("archived") == "false":
            continue
        handle = item.get("handle") or ""
        if handle in vistos:
            continue
        titulo = re.sub(r"\W+", "", (primer(item, "dc.title") or item.get("name") or "").lower())
        if titulo and titulo in titulos:
            continue
        flujo = pdf_principal(item)
        if flujo is None:
            continue
        vistos.add(handle)
        if titulo:
            titulos.add(titulo)
        candidatos.append((anio(item), indice, item, flujo))
    candidatos.sort(key=lambda candidato: (-candidato[0], candidato[1]))
    return candidatos[:cantidad]


def asignar_nombre(item, flujo, usados):
    handle = item.get("handle") or ""
    codigo = codigo_de(flujo)
    titulo = limpiar(primer(item, "dc.title") or item.get("name") or "", 110)
    base = limpiar(f"{codigo} - {titulo}" if titulo else codigo, 140)
    nombre = f"{base}.pdf"
    if nombre.lower() in usados:
        sufijo = limpiar(handle.replace("/", "-"), 30) or "duplicado"
        nombre = f"{base} [{sufijo}].pdf"
        contador = 2
        while nombre.lower() in usados:
            nombre = f"{base} [{sufijo}-{contador}].pdf"
            contador += 1
    usados.add(nombre.lower())
    return nombre


def descargar(flujo, destino):
    url = "https://repositorio.umsa.bo" + (
        flujo.get("retrieveLink")
        or f"/rest/bitstreams/{flujo['uuid']}/retrieve"
    )
    parcial = destino.with_suffix(destino.suffix + ".part")

    def intento():
        if parcial.exists():
            parcial.unlink()
        digest = hashlib.sha256()
        total = 0
        with urllib.request.urlopen(
            _solicitud(url, "application/pdf"), timeout=TIMEOUT
        ) as respuesta:
            tipo = (respuesta.headers.get("Content-Type") or "").lower()
            with parcial.open("wb") as salida:
                while True:
                    bloque = respuesta.read(64 * 1024)
                    if not bloque:
                        break
                    salida.write(bloque)
                    digest.update(bloque)
                    total += len(bloque)
        if total < 10 * 1024:
            raise Omitida("archivo demasiado pequeño")
        with parcial.open("rb") as comprobacion:
            if comprobacion.read(5) != b"%PDF-":
                raise Omitida(f"contenido no es PDF ({tipo or 'sin tipo'})")
        os.replace(parcial, destino)
        return total, digest.hexdigest()

    try:
        return con_reintentos(intento, url)
    except Exception:
        if parcial.exists():
            parcial.unlink()
        raise


def sha256_de(ruta):
    digest = hashlib.sha256()
    with ruta.open("rb") as archivo:
        for bloque in iter(lambda: archivo.read(1024 * 1024), b""):
            digest.update(bloque)
    return digest.hexdigest()


def escribir_csv(ruta, filas):
    temporal = ruta.with_suffix(".tmp")
    with temporal.open("w", encoding="utf-8-sig", newline="") as archivo:
        escritor = csv.DictWriter(archivo, fieldnames=CAMPOS)
        escritor.writeheader()
        for fila in filas:
            escritor.writerow({campo: fila.get(campo, "") for campo in CAMPOS})
    os.replace(temporal, ruta)


def crear_copia(destino, archivos, registro, limite_bytes):
    comprimido = destino / "tesis.tar.gz"
    usado = sum(ruta.stat().st_size for ruta in archivos)
    libre = shutil.disk_usage(destino).free
    if libre < usado + GB:
        registro(
            f"AVISO: no hay espacio suficiente para crear {comprimido.name}; "
            "se omite la copia comprimida."
        )
        return None
    if usado * 2 > limite_bytes:
        registro(
            f"AVISO: los PDF y su copia superarían el límite de "
            f"{limite_bytes / GB:.1f} GB; se omite la copia comprimida."
        )
        return None
    with tarfile.open(comprimido, "w:gz") as archivo:
        for ruta in archivos:
            archivo.add(ruta, arcname=ruta.name)
        csv_ruta = destino / "metadata.csv"
        if csv_ruta.exists():
            archivo.add(csv_ruta, arcname=csv_ruta.name)
    with tarfile.open(comprimido, "r:gz") as archivo:
        nombres = archivo.getnames()
    pdfs = [nombre for nombre in nombres if nombre.lower().endswith(".pdf")]
    registro(
        f"Copia comprimida: {comprimido.name} "
        f"({comprimido.stat().st_size / 1024 ** 2:.1f} MB, {len(pdfs)} PDF)"
    )
    return comprimido


def main():
    configurar_consola()
    parser = argparse.ArgumentParser(
        description="Descarga tesis de Informática (UMSA) desde el repositorio institucional."
    )
    parser.add_argument(
        "--limite", type=int, default=50, help="cantidad de tesis a descargar (50)"
    )
    parser.add_argument(
        "--limite-gb",
        type=float,
        default=50.0,
        help="límite de almacenamiento en GB (50)",
    )
    parser.add_argument(
        "--pausa", type=float, default=2.0, help="segundos entre descargas (2)"
    )
    parser.add_argument(
        "--carpeta", default="tesis", help="carpeta destino dentro de exploracion (tesis)"
    )
    parser.add_argument(
        "--simular", action="store_true", help="solo muestra la selección, sin descargar"
    )
    parser.add_argument(
        "--sin-copia", action="store_true", help="no crear tesis.tar.gz"
    )
    parser.add_argument(
        "--sobrescribir", action="store_true", help="volver a descargar PDF existentes"
    )
    args = parser.parse_args()

    raiz = Path(__file__).resolve().parent
    destino = (raiz / args.carpeta).resolve()
    destino.mkdir(parents=True, exist_ok=True)
    registro = Registro(destino / "descargas.log")
    registro(
        f"Inicio: Tesis - Carrera de Informática; objetivo {args.limite} PDF"
    )

    libre = shutil.disk_usage(destino).free
    limite_bytes = min(args.limite_gb * GB, libre - RESERVA_LIBRE)
    if limite_bytes <= 0:
        registro("ERROR: no hay espacio libre suficiente para el límite configurado.")
        return 1

    try:
        items = leer_items(registro)
    except Exception as error:
        registro(f"ERROR al consultar el repositorio: {error}")
        return 1

    plan = planificar(items, args.limite)
    if not plan:
        registro("ERROR: no se encontraron tesis con PDF descargable.")
        return 1

    usados = set()
    planificados = []
    for _, _, item, flujo in plan:
        planificados.append((item, flujo, asignar_nombre(item, flujo, usados)))

    if args.simular:
        registro(f"Simulación: {len(planificados)} tesis seleccionadas")
        total = 0
        for posicion, (item, flujo, nombre) in enumerate(planificados, 1):
            tamano = flujo.get("sizeBytes") or 0
            total += tamano
            registro(
                f"  {posicion:>2}. [{anio(item)}] {nombre} "
                f"({tamano / 1024 ** 2:.1f} MB)"
            )
        registro(f"Total estimado: {total / 1024 ** 2:.1f} MB")
        return 0

    filas = []
    usado = sum(ruta.stat().st_size for ruta in destino.glob("*.pdf"))
    descargadas = 0
    omitidas = 0
    errores = 0
    limite_alcanzado = False

    for posicion, (item, flujo, nombre) in enumerate(planificados, 1):
        ruta = destino / nombre
        handle = item.get("handle") or ""
        fila = {
            "codigo": codigo_de(flujo),
            "titulo": primer(item, "dc.title") or item.get("name") or "",
            "autores": "; ".join(valores(item, "dc.contributor.author")),
            "asesor": "; ".join(valores(item, "dc.contributor.advisor")),
            "anio": anio(item) or "",
            "programa": primer(item, "dc.identifier.citation"),
            "grado": primer(item, "dc.thesisdegreename"),
            "handle": handle,
            "archivo": nombre,
            "url": f"https://repositorio.umsa.bo/handle/{handle}" if handle else "",
        }

        if ruta.exists() and not args.sobrescribir:
            try:
                with ruta.open("rb") as comprobacion:
                    es_pdf = comprobacion.read(5) == b"%PDF-"
            except OSError:
                es_pdf = False
            if es_pdf:
                tamano = ruta.stat().st_size
                fila.update(
                    estado="ya_existia", bytes=tamano, sha256=sha256_de(ruta)
                )
                filas.append(fila)
                descargadas += 1
                registro(f"[{posicion:>2}/{len(planificados)}] ya existe: {nombre}")
                continue

        if ruta.exists() and args.sobrescribir:
            usado = max(0, usado - ruta.stat().st_size)

        estimado = flujo.get("sizeBytes") or 0
        if usado + estimado > limite_bytes:
            limite_alcanzado = True
            registro(
                f"AVISO: límite de {limite_bytes / GB:.1f} GB alcanzado; "
                "se detiene la descarga."
            )
            break

        try:
            tamano, sha = descargar(flujo, ruta)
        except Omitida as error:
            omitidas += 1
            fila.update(estado=f"omitida: {error}", bytes=0, sha256="")
            filas.append(fila)
            registro(
                f"[{posicion:>2}/{len(planificados)}] omitida: {nombre} ({error})"
            )
            time.sleep(args.pausa)
            continue
        except Exception as error:
            errores += 1
            fila.update(estado=f"error: {error}", bytes=0, sha256="")
            filas.append(fila)
            registro(
                f"[{posicion:>2}/{len(planificados)}] ERROR: {nombre} ({error})"
            )
            time.sleep(args.pausa)
            continue

        usado += tamano
        descargadas += 1
        fila.update(estado="descargada", bytes=tamano, sha256=sha)
        filas.append(fila)
        registro(
            f"[{posicion:>2}/{len(planificados)}] descargada: {nombre} "
            f"({tamano / 1024 ** 2:.1f} MB)"
        )
        time.sleep(args.pausa)

    escribir_csv(destino / "metadata.csv", filas)

    if not args.sin_copia:
        pdfs = [
            destino / fila["archivo"]
            for fila in filas
            if fila.get("estado") in ("descargada", "ya_existia")
            and (destino / fila["archivo"]).exists()
        ]
        if pdfs:
            crear_copia(destino, pdfs, registro, limite_bytes)

    registro(
        f"Resumen: {descargadas} disponibles, {omitidas} omitidas, "
        f"{errores} errores, {len(filas)} registros en metadata.csv"
    )
    if limite_alcanzado:
        registro(
            "AVISO: la descarga se detuvo por el límite de almacenamiento configurado."
        )
    return 0 if errores == 0 else 2


if __name__ == "__main__":
    raise SystemExit(main())
