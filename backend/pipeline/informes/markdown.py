from html import escape

from ..reglas.estructura import Informe


def generar_markdown(nombre: str, informe: Informe) -> str:
    detectadas = sum(seccion.detectada for seccion in informe.secciones)
    paginas_sin_texto = informe.paginas_sin_texto if informe.paginas_sin_texto is not None else "Solo PDF"
    lineas = [
        "# Informe de revisión de tesis",
        "",
        f"**Documento** · {escape(nombre)}",
        "**Alcance** · Revisión básica de estructura y conteo de palabras.",
        f"**Palabras analizadas** · {informe.palabras}",
        f"**Encabezados detectados** · {detectadas} de {len(informe.secciones)}",
        f"**Páginas sin texto extraíble** · {paginas_sin_texto}",
        f"**Orden detectado** · {' → '.join(informe.orden) or 'Sin encabezados reconocibles'}",
        "",
        "## Secciones",
        "",
    ]
    for seccion in informe.secciones:
        estado = "Detectada" if seccion.detectada else "Por verificar"
        lineas.append(f"- **{seccion.nombre}** · {estado}")

    lineas.extend(["", "## Hallazgos", ""])
    for hallazgo in informe.hallazgos:
        lineas.append(f"- **{hallazgo.titulo}** · {hallazgo.detalle}")
    if not informe.hallazgos:
        lineas.append("La revisión básica no señaló hallazgos.")
    return "\n".join(lineas) + "\n"
