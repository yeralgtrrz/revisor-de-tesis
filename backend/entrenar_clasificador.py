import argparse
from collections import Counter
import gzip
from hashlib import sha256
import json
import math
from pathlib import Path
import random
import re
import tarfile
from tempfile import NamedTemporaryFile

import pymupdf
import torch
from torch import nn

from .pipeline.clasificador.modelo import (
    CLASES, DIMENSION, VERSION_MODELO, Clasificador, caracteristicas, titulo_candidato,
)
from .pipeline.reglas.estructura import SECCION_POR_TITULO


BASE = Path(__file__).resolve().parent
SALIDA = BASE / "models" / "clasificador"
ARCHIVO_PREDETERMINADO = BASE.parent / "exploracion" / "tesis" / "tesis.tar.gz"
SEMILLA = 1709
FILA_INDICE = re.compile(r"(?:\.{2,}|…+|\s{2,})\s*\d+\s*$")
RUIDO = ("figura ", "tabla ", "ilustracion ", "grafico ", "anexo ")
VARIANTES = {
    "Resumen": r"resumen (?:general|del proyecto|del trabajo)|summary",
    "Introducción": r"introduccion (?:al proyecto|a la investigacion|del proyecto)|presentacion del proyecto",
    "Objetivos": r"(?:definicion|planteamiento) de (?:los )?objetivos|objetivos? especificos?|objetivo general y especificos",
    "Metodología": r"metodologia (?:de investigacion|del estudio|del proyecto|de desarrollo)|marco metodologico de la investigacion|diseno de la investigacion|enfoque metodologico",
    "Resultados": r"(?:evaluacion|discusion|interpretacion|sintesis) de (?:los )?resultados|pruebas y resultados|resultados (?:obtenidos|experimentales|y conclusiones)|discusion y resultados",
    "Conclusiones": r"conclusiones (?:generales|finales|del proyecto)|conclusion y recomendaciones|consideraciones finales",
    "Referencias": r"referencias (?:bibliograficas y webgrafia|consultadas|y bibliografia)|bibliografia consultada|bibliografia y webgrafia",
}
PATRONES = [(nombre, re.compile(patron)) for nombre, patron in VARIANTES.items()]


def etiquetar(titulo):
    clase = SECCION_POR_TITULO.get(titulo)
    if clase:
        return CLASES.index(clase)
    for nombre, patron in PATRONES:
        if patron.fullmatch(titulo):
            return CLASES.index(nombre)
    return 0


def extraer_muestras(contenido, identificador):
    indice, cuerpo = set(), set()
    with pymupdf.open(stream=contenido, filetype="pdf") as pdf:
        if pdf.needs_pass:
            raise ValueError("PDF protegido con contraseña")
        for _, encabezado, _ in pdf.get_toc():
            if titulo := titulo_candidato(encabezado):
                indice.add(titulo)
        for numero, pagina in enumerate(pdf):
            for linea in pagina.get_text(sort=True).splitlines():
                sin_pagina = FILA_INDICE.sub("", linea) if numero < 26 else linea
                if sin_pagina != linea:
                    if titulo := titulo_candidato(sin_pagina):
                        indice.add(titulo)
                elif (titulo := titulo_candidato(linea)) and not linea.rstrip().endswith((".", ",", ";")):
                    cuerpo.add(titulo)

    indice = {titulo for titulo in indice if not titulo.startswith(RUIDO)}
    positivos = {titulo: clase for titulo in indice | cuerpo if (clase := etiquetar(titulo))}
    if not positivos:
        raise ValueError("No se encontraron encabezados etiquetables")
    rng = random.Random(f"{SEMILLA}:{identificador}")
    negativos_indice = sorted(indice - positivos.keys())
    negativos_cuerpo = sorted(cuerpo - indice - positivos.keys())
    negativos = rng.sample(negativos_indice, min(100, len(negativos_indice)))
    negativos.extend(rng.sample(negativos_cuerpo, min(110, len(negativos_cuerpo))))
    return sorted([*positivos.items(), *((titulo, 0) for titulo in negativos)])


def incorporar_archivo(ruta, tesis):
    with tarfile.open(ruta, "r|gz") as archivo:
        for miembro in archivo:
            if not miembro.isfile() or Path(miembro.name).suffix.lower() != ".pdf":
                continue
            with archivo.extractfile(miembro) as pdf:
                contenido = pdf.read()
            identificador = sha256(contenido).hexdigest()
            if identificador in tesis:
                continue
            try:
                muestras = extraer_muestras(contenido, identificador)
            except (pymupdf.FileDataError, RuntimeError, ValueError) as error:
                print(f"Omitido {miembro.name} ({error})", flush=True)
                continue
            tesis[identificador] = {"grupo": "entrenamiento", "muestras": muestras}
            print(f"Tesis preparada {len(tesis)} ({len(muestras)} ejemplos)", flush=True)


def reservar_tesis(tesis):
    ids = sorted(tesis)
    random.Random(SEMILLA).shuffle(ids)
    cantidad = max(1, len(ids) // 10)
    for grupo, seleccion in (("validación", ids[:cantidad]), ("prueba", ids[cantidad:2 * cantidad])):
        for identificador in seleccion:
            tesis[identificador]["grupo"] = grupo


def lote(muestras):
    indices, limites, escalas, etiquetas = [], [0], [], []
    for rasgos, etiqueta in muestras:
        indices.extend(rasgos)
        limites.append(len(indices))
        escalas.append(1 / math.sqrt(len(rasgos)))
        etiquetas.append(etiqueta)
    return torch.tensor(indices), torch.tensor(limites), torch.tensor(escalas).unsqueeze(1), torch.tensor(etiquetas)


def puntuar(modelo, datos):
    with torch.inference_mode():
        return (modelo(*datos[:2]) * datos[2]).softmax(dim=1).max(dim=1)


def medir(muestras, prediccion, umbral):
    reales = [etiqueta for _, etiqueta in muestras]
    clases = prediccion.indices.tolist()
    confianza = prediccion.values.tolist()
    detectados = correctos = esperados = 0
    for (titulo, real), clase, probabilidad in zip(muestras, clases, confianza):
        if titulo in SECCION_POR_TITULO:
            continue
        esperados += bool(real)
        if clase and probabilidad >= umbral:
            detectados += 1
            correctos += clase == real
    return {
        "exactitud": round(sum(a == b for a, b in zip(reales, clases)) / len(reales), 4),
        "adicionales_detectados": detectados,
        "adicionales_correctos": correctos,
        "adicionales_esperados": esperados,
        "precision_adicional": round(correctos / detectados, 4) if detectados else None,
    }


def calibrar(muestras, prediccion):
    mejor = (0, 1.0)
    for umbral in (0.80, 0.85, 0.90, 0.93, 0.95, 0.97, 0.98, 0.99, 0.995, 0.999):
        medida = medir(muestras, prediccion, umbral)
        if (medida["precision_adicional"] or 0) >= 0.95:
            mejor = max(mejor, (medida["adicionales_correctos"], umbral))
    return mejor


def guardar(ruta, escribir):
    ruta.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=ruta.parent, prefix=ruta.name, suffix=".tmp", delete=False) as temporal:
        provisional = Path(temporal.name)
        try:
            escribir(temporal)
        except BaseException:
            temporal.close()
            provisional.unlink(missing_ok=True)
            raise
    try:
        provisional.replace(ruta)
    finally:
        provisional.unlink(missing_ok=True)


def entrenar(args):
    torch.manual_seed(SEMILLA)
    torch.set_num_threads(2)
    tesis, epoca_inicial, mejor = {}, 0, None
    modelo = nn.EmbeddingBag(DIMENSION, len(CLASES), mode="sum", include_last_offset=True)
    nn.init.zeros_(modelo.weight)
    optimizador = torch.optim.AdamW(modelo.parameters(), lr=0.015)
    if args.reanudar:
        estado = torch.load(args.reanudar, map_location="cpu", weights_only=True)
        if estado["version"] != VERSION_MODELO or estado["clases"] != list(CLASES):
            raise ValueError("El punto de control tiene un formato incompatible.")
        tesis, epoca_inicial, mejor = estado["tesis"], estado["epoca"], estado["mejor"]
        modelo.load_state_dict(estado["modelo"])
        optimizador.load_state_dict(estado["optimizador"])

    archivos = args.archivo or ([] if args.reanudar else [ARCHIVO_PREDETERMINADO])
    for ruta in archivos:
        incorporar_archivo(ruta, tesis)
    if not args.reanudar:
        if len(tesis) < 3:
            raise ValueError("Se necesitan al menos tres tesis con encabezados etiquetables.")
        reservar_tesis(tesis)

    grupos = {
        grupo: [muestra for doc in tesis.values() if doc["grupo"] == grupo for muestra in doc["muestras"]]
        for grupo in ("entrenamiento", "validación", "prueba")
    }
    documentos = Counter(doc["grupo"] for doc in tesis.values())
    print(f"Tesis por grupo: {dict(documentos)}", flush=True)
    codificados = {
        grupo: [(caracteristicas(titulo), etiqueta) for titulo, etiqueta in muestras]
        for grupo, muestras in grupos.items()
    }
    train = codificados["entrenamiento"]
    validacion = lote(codificados["validación"])
    prueba = lote(codificados["prueba"])
    conteos = Counter(etiqueta for _, etiqueta in train)
    pesos = torch.tensor([(len(train) / max(1, conteos[i])) ** 0.35 for i in range(len(CLASES))])
    perdida = nn.CrossEntropyLoss(weight=pesos)
    punto_control = args.salida / "punto_control.pt"

    for epoca in range(epoca_inicial + 1, epoca_inicial + args.epocas + 1):
        orden = list(range(len(train)))
        random.Random(SEMILLA + epoca).shuffle(orden)
        total = 0.0
        for inicio in range(0, len(orden), 128):
            indices, limites, escala, etiquetas = lote([train[i] for i in orden[inicio:inicio + 128]])
            optimizador.zero_grad(set_to_none=True)
            error = perdida(modelo(indices, limites) * escala, etiquetas)
            error.backward()
            optimizador.step()
            total += error.item() * len(etiquetas)

        prediccion = puntuar(modelo, validacion)
        aciertos, umbral = calibrar(grupos["validación"], prediccion)
        medida = medir(grupos["validación"], prediccion, umbral)
        criterio = (aciertos, medida["exactitud"])
        if mejor is None or criterio > tuple(mejor["criterio"]):
            mejor = {"pesos": modelo.weight.detach().clone(), "criterio": criterio,
                     "umbral": umbral, "epoca": epoca, "validacion": medida}
        estado = {"version": VERSION_MODELO, "clases": list(CLASES), "tesis": tesis, "epoca": epoca,
                  "modelo": modelo.state_dict(), "optimizador": optimizador.state_dict(), "mejor": mejor}
        guardar(punto_control, lambda temporal: torch.save(estado, temporal))
        print(f"Época {epoca} | pérdida {total / len(train):.4f} | validación {medida}", flush=True)

    with torch.no_grad():
        modelo.weight.copy_(mejor["pesos"])
    metricas = {"tesis": dict(documentos), "ejemplos": {g: len(m) for g, m in grupos.items()},
                "epoca_exportada": mejor["epoca"], "validacion": mejor["validacion"],
                "prueba": medir(grupos["prueba"], puntuar(modelo, prueba), mejor["umbral"])}
    datos = {"version": VERSION_MODELO, "clases": list(CLASES), "umbral": mejor["umbral"],
             "metricas": metricas, "pesos": {str(i): fila for i, fila in enumerate(mejor["pesos"].tolist()) if any(fila)}}
    destino = args.salida / "modelo.json.gz"
    guardar(destino, lambda temporal: temporal.write(gzip.compress(json.dumps(datos, ensure_ascii=False).encode("utf-8"))))
    Clasificador.cargar(destino)
    metricas_legibles = json.dumps({"umbral": mejor["umbral"], "metricas": metricas}, ensure_ascii=False, indent=2) + "\n"
    guardar(args.salida / "metricas.json", lambda temporal: temporal.write(metricas_legibles.encode("utf-8")))
    print(json.dumps(metricas, ensure_ascii=False, indent=2), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Entrena el clasificador local de encabezados de tesis.")
    parser.add_argument("--archivo", type=Path, action="append", help="Archivo tar.gz con PDF. Se puede repetir.")
    parser.add_argument("--reanudar", type=Path, help="Punto de control .pt existente.")
    parser.add_argument("--salida", type=Path, default=SALIDA, help="Carpeta para el modelo y el punto de control.")
    parser.add_argument("--epocas", type=int, default=20, help="Número de épocas adicionales.")
    argumentos = parser.parse_args()
    if argumentos.epocas < 1:
        parser.error("--epocas debe ser al menos 1")
    entrenar(argumentos)
