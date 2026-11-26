"""
Agente de IA (Google Gemini, capa gratuita) para estadísticas macroeconómicas del Ecuador (BCE Data).

Réplica fiel de la arquitectura de la autora:
- El modelo NO inventa números: llama a funciones deterministas que calculan con pandas sobre los
  datos descargados de la API oficial del BCE (BCEData), y luego redacta la respuesta.
- Si un modelo está saturado (503, 429) o no existe (404), reintenta y prueba automáticamente con otro.
- Si no hay API key de Gemini o fallan todos los modelos, activa un fallback determinista inmediato.
"""

import json
import os
import re
import time
from datetime import date
from typing import Any, Dict, List, Optional, Tuple, Union

import pandas as pd

from datos import (
    BASE_URL,
    CATALOGO,
    NOMBRES,
    BCEDataClient,
    agregar_anual,
    buscar_en_indice,
    cargar,
    exportar_datos_series,
    indice_series,
    info_serie,
    normalize_text,
    transformar,
)
from operaciones_macro import (
    CATALOGO_OPERACIONES_31,
    despachar_dos_series,
    despachar_multiserie,
    despachar_serie_unica,
    despachar_tramos_temporales,
)

MAX_FILAS = 400
TRANSITORIOS = ("503", "UNAVAILABLE", "429", "RESOURCE_EXHAUSTED", "500", "INTERNAL", "DEADLINE")
EXCLUIR = ("image", "tts", "live", "audio", "embedding", "robotics", "computer-use", "thinking-exp")

_CTX: dict = {}
LLAMADAS: list = []


# ----------------------------------------------------------------------------
# Cálculos (los hace pandas, no el modelo)
# ----------------------------------------------------------------------------
def _resolver(ctx, nombre: str) -> str:
    """Acepta el nombre aunque el modelo lo escriba distinto (mayúsculas, tildes, ruta o parte del nombre),
    resolviendo tanto en el catálogo base como en el índice completo de los 81 cuadros de BCEData."""
    # Claves de cualquier serie de BCE Data ('bce:grupo:frecuencia:unidad:token') pasan directo
    if str(nombre).startswith("bce:"):
        return str(nombre)

    nombres = ctx.get("nombres", NOMBRES)
    if nombre in nombres:
        return nombre

    n = normalize_text(nombre)
    # 1. Coincidencia normalizada exacta en catálogo
    for x in nombres:
        if normalize_text(x) == n:
            return x

    # 2. Búsqueda por alias exacto en el catálogo
    for k, v in CATALOGO.items():
        aliases = [normalize_text(a) for a in v.get("aliases", [])]
        if n in aliases:
            return k

    # 3. Coincidencia exacta de nombre o ruta en el índice completo de BCEData (los 81 cuadros)
    try:
        idx = indice_series()
        for e in idx:
            if n == normalize_text(e.get("nombre", "")) or n == normalize_text(e.get("ruta", "")):
                return e["clave"]
    except Exception:
        idx = []

    # 4. Coincidencia por subcadenas en el catálogo o sus alias
    cand = [x for x in nombres if n in normalize_text(x) or normalize_text(x) in n]
    if len(cand) == 1:
        return cand[0]
    elif len(cand) > 1:
        cand.sort(key=lambda x: len(x), reverse=True)
        return cand[0]

    for k, v in CATALOGO.items():
        aliases = [normalize_text(a) for a in v.get("aliases", []) if len(a) > 3]
        if any(a in n for a in aliases):
            return k

    # 5. Búsqueda inteligente en el índice completo de los 81 cuadros de BCEData
    if idx:
        hallazgos = buscar_en_indice(nombre, idx, limit=3)
        if hallazgos:
            return hallazgos[0]["clave"]

    raise ValueError(f"Indicador '{nombre}' no reconocido. Usa buscar_indicador para consultar el índice completo de BCEData.")


def _serie(ctx, nombre: str, trans: str, desde=None, hasta=None) -> pd.Series:
    resolved = _resolver(ctx, nombre)
    df, _ = ctx["cargar"](resolved)
    if df.empty or "valor" not in df.columns:
        return pd.Series(dtype=float)
    s = transformar(df["valor"], trans)
    if desde:
        try:
            s = s[s.index >= pd.Timestamp(desde)]
        except Exception:
            pass
    if hasta:
        try:
            s = s[s.index <= pd.Timestamp(hasta)]
        except Exception:
            pass
    return s.dropna()


def _fmt_idx(i) -> str:
    return str(i.date()) if hasattr(i, "date") else str(i)


def _filas(s: pd.Series) -> list:
    return [{"periodo": _fmt_idx(i), "valor": round(float(v), 4)} for i, v in s.items()]


_PAISES_BILATERALES_ITER = (
    "estados unidos", "china", "colombia", "mexico", "peru", "alemania",
    "panama", "espana", "japon", "brasil", "rusia", "corea", "paises bajos",
    "chile", "italia", "vietnam"
)


def _extraer_series_de_cuadro(
    client_bce: BCEDataClient,
    id_grupo: int,
    frecuencia: str,
    unidad: str,
    nombre_cuadro: str,
    filtro_ruta: Optional[str] = None
) -> List[Dict[str, Any]]:
    """Extrae rápidamente todas las filas con datos de un cuadro específico de BCEData con su último valor y metadatos."""
    salida = []
    try:
        grid = client_bce.get_grid(id_grupo=id_grupo, frecuencia=frecuencia, unidad=unidad)
        cols = grid.get("columns") or grid.get("cols") or []
        filas = grid.get("rows") or grid.get("filas") or []
        for r in filas:
            tok = r.get("token")
            if not tok or not client_bce._fila_tiene_datos(r):
                continue
            label = (r.get("label") or r.get("ruta") or "").strip()
            ruta = (r.get("ruta") or label).strip()
            if filtro_ruta and normalize_text(filtro_ruta) not in normalize_text(ruta):
                continue
            datos_fila = [d for d in client_bce._valores_fila(r, cols) if d.get("valor") is not None]
            if not datos_fila:
                continue
            clave = f"bce:{id_grupo}:{frecuencia}:{unidad}:{tok}"
            salida.append({
                "id": clave,
                "clave": clave,
                "indicador": clave,
                "nombre": label,
                "ruta": ruta,
                "unidad": unidad,
                "frecuencia": frecuencia,
                "cuadro": nombre_cuadro,
                "desde": datos_fila[0]["periodo_col"],
                "hasta": datos_fila[-1]["periodo_col"],
                "ultimo_periodo": datos_fila[-1]["periodo_col"],
                "ultimo_valor": round(float(datos_fila[-1]["valor"]), 4),
                "observaciones": len(datos_fila),
                "origen": "BCE Data (Oficial)"
            })
    except Exception:
        pass
    return salida


def _buscar_series_familia_bce(consulta: str, limit: int = 30) -> List[Dict[str, Any]]:
    """
    Resuelve familias completas de series (ej. IPX en Cuadros 132 y 134, IPM en Cuadros 133 y 134,
    ITER en Cuadro 6) y prioriza coincidencias exactas de series globales/agregadas ('EFECTIVO REAL',
    'TOTAL') frente a series bilaterales por país salvo que el país se solicite explícitamente.
    """
    q = normalize_text(consulta)
    if not q:
        return []
    client_bce = BCEDataClient()
    resultados: List[Dict[str, Any]] = []

    # 1. Familia ITER / Tipo de Cambio Efectivo Real (Cuadro 6 - 3.4.1)
    if any(k in q for k in ("iter", "tipo de cambio", "cambio efectivo", "cambio real", "tcr")) or (
        any(p in q for p in _PAISES_BILATERALES_ITER) and any(k in q for k in ("iter", "cambio", "bilateral"))
    ):
        series_c6 = _extraer_series_de_cuadro(
            client_bce, 6, "Mensual", "Indice", "Cuadro 6 (3.4.1 Ecuador: Índices de Tipo de Cambio Real)"
        )
        pais_solicitado = next((p for p in _PAISES_BILATERALES_ITER if p in q), None)
        if pais_solicitado:
            # Si pidió explícitamente un país bilateral (ej. 'ITER Perú'), colocarlo primero
            exactas_pais = [s for s in series_c6 if pais_solicitado in normalize_text(f"{s['nombre']} {s['ruta']}")]
            otras = [s for s in series_c6 if s not in exactas_pais]
            resultados.extend(exactas_pais + otras)
        else:
            # Si pidió 'ITER', 'ITER efectivo' o 'Índice de Tipo de Cambio Efectivo Real',
            # priorizar estrictamente la serie global 'EFECTIVO REAL' y excluir bilaterales si pidió solo 'efectivo'
            efectivo = [s for s in series_c6 if "efectivo real" in normalize_text(f"{s['nombre']} {s['ruta']}")]
            bilaterales = [s for s in series_c6 if s not in efectivo]
            if "efectivo" in q and "bilateral" not in q and "todos" not in q and "indices" not in q:
                resultados.extend(efectivo)
            else:
                resultados.extend(efectivo + bilaterales)

    # 2. Familia IPX / Índices de Precios, Valor y Volumen de Exportaciones (Cuadros 132 y 134)
    if any(k in q for k in ("ipx", "precio de exportac", "precios de exportac", "precios exportac", "indice de exportac", "indices de exportac", "valor de exportac", "volumen de exportac", "ivx", "iqx")):
        filtro_sub = "Índice de precios de exportaciones"
        if "valor" in q or "ivx" in q:
            filtro_sub = "Índice de valor de exportaciones"
        elif "volumen" in q or "iqx" in q:
            filtro_sub = "Índice de volumen de exportaciones"
        series_132 = _extraer_series_de_cuadro(
            client_bce, 132, "Mensual", "Indice",
            "Cuadro 132 (3.5.1 Índices de Precios, Valor y Volumen de Exportaciones por Grupo de Productos)",
            filtro_ruta=filtro_sub
        )
        series_134 = _extraer_series_de_cuadro(
            client_bce, 134, "Mensual", "Indice",
            "Cuadro 134 (3.5.3 Índices IPX - IPM - ITI)"
        )
        resultados.extend(series_132 + series_134)

    # 3. Familia IPM / Índices de Precios de Importaciones (Cuadros 133 y 134)
    if any(k in q for k in ("ipm", "precio de importac", "precios de importac", "precios importac", "indice de importac", "indices de importac")):
        series_133 = _extraer_series_de_cuadro(
            client_bce, 133, "Mensual", "Indice",
            "Cuadro 133 (3.5.2 Índices de Precios, Valor y Volumen de Importaciones por Uso o Destino Económico)",
            filtro_ruta="Índice de precios de importaciones"
        )
        series_134 = _extraer_series_de_cuadro(
            client_bce, 134, "Mensual", "Indice",
            "Cuadro 134 (3.5.3 Índices IPX - IPM - ITI)"
        )
        resultados.extend(series_133 + series_134)

    # 4. Familia ITI / Términos de Intercambio (Cuadro 134)
    if "iti" in q or "terminos de intercambio" in q:
        series_134 = _extraer_series_de_cuadro(
            client_bce, 134, "Mensual", "Indice",
            "Cuadro 134 (3.5.3 Índices IPX - IPM - ITI)"
        )
        resultados.extend(series_134)

    # 5. Cuentas Nacionales: Enfoque del Ingreso (Cuadro 92 - 4.3.3, cobertura 2018-2024)
    if any(k in q for k in ("enfoque del ingreso", "cuadro 92", "4 3 3", "remuneraciones", "excedente bruto", "ingreso mixto", "otros elementos del pib")):
        series_92 = _extraer_series_de_cuadro(
            client_bce, 92, "Anual", "Millones de USD",
            "Cuadro 92 (4.3.3 Producto interno bruto (PIB): Enfoque del ingreso)"
        )
        resultados.extend(series_92)

    # 6. Cuentas Nacionales Anuales: PIB (prioriza Cuadros 90 y 93 sobre Trimestral 95 y VAB 91)
    pide_pib = any(k in q for k in ("pib", "producto interno bruto", "crecimiento del pib", "crecimiento pib", "cuentas nacionales"))
    pide_trimestral = any(k in q for k in ("trimestral", "trimestre", "t1", "t2", "t3", "t4"))
    pide_vab = any(k in q for k in ("vab", "valor agregado", "enfoque de la produccion", "cuadro 91"))
    if pide_pib and not pide_trimestral and not pide_vab:
        # Extraer series principales de PIB Anual en Cuadro 90 (Variación %, Volúmenes encadenados 2018=100, Precios corrientes y Per cápita)
        s90_var = _extraer_series_de_cuadro(
            client_bce, 90, "Anual", "Contribución a la variación porcentual",
            "Cuadro 90 (4.3.1 Producto Interno Bruto (PIB): Enfoque del Gasto)",
            filtro_ruta="producto interno bruto"
        )
        s90_real = _extraer_series_de_cuadro(
            client_bce, 90, "Anual", "Millones de USD encadenados de volumen con año de referencia 2018 , 2018=100",
            "Cuadro 90 (4.3.1 Producto Interno Bruto (PIB): Enfoque del Gasto)",
            filtro_ruta="producto interno bruto"
        )
        s90_nom = _extraer_series_de_cuadro(
            client_bce, 90, "Anual", "Millones de USD",
            "Cuadro 90 (4.3.1 Producto Interno Bruto (PIB): Enfoque del Gasto)",
            filtro_ruta="producto interno bruto"
        )
        s93_nom = _extraer_series_de_cuadro(
            client_bce, 93, "Anual", "Millones de USD",
            "Cuadro 93 (4.3.4 Principales Agregados Macroeconómicos)",
            filtro_ruta="producto interno bruto"
        )
        s90_pc_nom = _extraer_series_de_cuadro(
            client_bce, 90, "Anual", "USD",
            "Cuadro 90 (4.3.1 Producto Interno Bruto (PIB): Enfoque del Gasto)",
            filtro_ruta="pib per capita"
        )
        s90_pc_real = _extraer_series_de_cuadro(
            client_bce, 90, "Anual", "USD, 2018=100",
            "Cuadro 90 (4.3.1 Producto Interno Bruto (PIB): Enfoque del Gasto)",
            filtro_ruta="pib per capita"
        )
        if "crecimiento" in q or "variacion" in q or "tasa" in q:
            resultados.extend(s90_var + s90_real + s90_nom + s93_nom + s90_pc_real + s90_pc_nom)
        elif "real" in q or "encadenado" in q or "constante" in q or "volumen" in q:
            resultados.extend(s90_real + s90_var + s90_nom + s93_nom + s90_pc_real + s90_pc_nom)
        else:
            resultados.extend(s90_nom + s90_real + s90_var + s93_nom + s90_pc_nom + s90_pc_real)

    return resultados[:limit]


def ejecutar(nombre_tool: str, a: dict, ctx: dict):
    """Despacha la ejecución en pandas de la herramienta invocada por Gemini."""
    if nombre_tool == "listar_indicadores":
        salida = []
        for n in ctx.get("nombres", NOMBRES):
            meta = CATALOGO.get(n, {})
            salida.append({
                "indicador": n,
                "unidad": meta.get("unidad", ""),
                "frecuencia": meta.get("frecuencia", ""),
                "cuadro": f"Cuadro {meta.get('grupo', '')}",
                "ruta": meta.get("ruta", "")
            })
        try:
            idx = indice_series()
            cuadros_unicos = sorted(list({f"Cuadro {e['id_grupo']}: {e['cuadro']}" for e in idx}))
            return {
                "catalogo_destacado": salida,
                "total_series_bcedata_indexadas": len(idx),
                "total_cuadros_oficiales": len(cuadros_unicos),
                "cuadros_disponibles_para_buscar_indicador": cuadros_unicos
            }
        except Exception:
            return salida

    if nombre_tool in ("buscar_indicador", "buscar_series"):
        consulta_raw = a.get("consulta") or a.get("query") or ""
        q = normalize_text(consulta_raw)
        resultados = []
        vistos = set()

        # 1. Familias completas y cuadros especializados (IPX, IPM, ITER, ITI, PIB) con coincidencia exacta
        for item in _buscar_series_familia_bce(consulta_raw, limit=30):
            ind_key = item["id"]
            if ind_key not in vistos:
                resultados.append({
                    "id": ind_key,
                    "clave": ind_key,
                    "indicador": ind_key,
                    "nombre": item["nombre"],
                    "ruta": item["ruta"],
                    "unidad": item["unidad"],
                    "frecuencia": item["frecuencia"],
                    "cuadro": item["cuadro"],
                    "desde": item["desde"],
                    "hasta": item["hasta"],
                    "ultimo_periodo": item.get("ultimo_periodo"),
                    "ultimo_valor": item.get("ultimo_valor")
                })
                vistos.add(ind_key)

        # 2. Catálogo curado principal
        pide_pib_b = any(w in q for w in ("pib", "producto interno bruto", "crecimiento"))
        pide_trim_b = any(w in q for w in ("trimestral", "trimestre"))
        pide_vab_b = any(w in q for w in ("vab", "valor agregado"))
        for n, meta in CATALOGO.items():
            grupo_m = meta.get("grupo")
            if pide_pib_b and not pide_vab_b and grupo_m == 91:
                continue
            if pide_pib_b and not pide_trim_b and grupo_m == 95:
                continue
            txt = normalize_text(f"{n} {' '.join(meta.get('aliases', []))}")
            if q and (q in txt or any(w in txt for w in q.split() if len(w) >= 3)):
                if n not in vistos:
                    resultados.append({
                        "id": n,
                        "clave": n,
                        "indicador": n,
                        "nombre": n,
                        "ruta": meta.get("ruta", ""),
                        "unidad": meta.get("unidad"),
                        "frecuencia": meta.get("frecuencia"),
                        "cuadro": f"Cuadro {grupo_m}"
                    })
                    vistos.add(n)

        # 3. Índice completo local de TODAS las series de los 81 cuadros de BCEData (insensible a tildes y con sinónimos)
        try:
            for e in buscar_en_indice(consulta_raw, indice_series(), limit=30):
                clave = e["clave"]
                if clave not in vistos:
                    resultados.append({
                        "id": clave,
                        "clave": clave,
                        "indicador": clave,
                        "nombre": e["nombre"],
                        "ruta": e["ruta"],
                        "unidad": e["unidad"],
                        "frecuencia": e["frecuencia"],
                        "cuadro": f"Cuadro {e['id_grupo']} ({e['cuadro']})",
                        "desde": e.get("desde", ""),
                        "hasta": e.get("hasta", ""),
                        "ultimo_periodo": e.get("ultimo_periodo", e.get("hasta", "")),
                        "ultimo_valor": e.get("ultimo_valor")
                    })
                    vistos.add(clave)
        except Exception:
            pass

        # 4. Respaldo con el endpoint search-series del servidor BCE
        if len(resultados) < 15:
            try:
                client_bce = BCEDataClient()
                for it in client_bce.search_series(consulta_raw, limit=15):
                    tok = it.get("token")
                    gid = it.get("id_grupo")
                    frec = it.get("frecuencia", "")
                    uni = it.get("unidad", "")
                    if not tok or not gid:
                        continue
                    clave = f"bce:{gid}:{frec}:{uni}:{tok}"
                    if clave not in vistos:
                        resultados.append({
                            "id": clave,
                            "clave": clave,
                            "indicador": clave,
                            "nombre": it.get("nombre_serie") or it.get("ruta") or clave,
                            "ruta": it.get("ruta") or "",
                            "unidad": uni,
                            "frecuencia": frec,
                            "cuadro": f"{it.get('cod_grupo', f'Cuadro {gid}')} {it.get('nom_grupo', '')}".strip()
                        })
                        vistos.add(clave)
            except Exception:
                pass

        return resultados[:35]

    trans = a.get("transformacion", "nivel")

    if nombre_tool == "consultar_serie":
        resolved_key = _resolver(ctx, a["indicador"])
        _, info_meta = ctx["cargar"](resolved_key)
        agregacion = a.get("agregacion", "ninguna")
        s_full = agregar_anual(_serie(ctx, resolved_key, trans), agregacion)
        s = agregar_anual(
            _serie(ctx, resolved_key, trans, a.get("desde"), a.get("hasta")),
            agregacion
        )
        rango_disp = f"{_fmt_idx(s_full.index[0])} a {_fmt_idx(s_full.index[-1])}" if not s_full.empty else "Sin datos"
        nombre_oficial = info_meta.get("nombre_serie", info_meta.get("indicador", a["indicador"]))
        cuadro_oficial = info_meta.get("cuadro", "")
        if s.empty:
            periodo_req = f"{a.get('desde', '')} a {a.get('hasta', '')}".strip(" a") or "el período solicitado"
            return {
                "indicador": info_meta.get("indicador", a["indicador"]),
                "nombre_serie": nombre_oficial,
                "clave": resolved_key,
                "cuadro": cuadro_oficial,
                "ruta": info_meta.get("ruta", ""),
                "unidad": info_meta.get("unidad", ""),
                "frecuencia": info_meta.get("frecuencia", ""),
                "rango_oficial_disponible_bcedata": rango_disp,
                "total_filas": 0,
                "valores_por_periodo": {},
                "datos": [],
                "mensaje_sin_datos": (
                    f"No existen datos disponibles en BCEData para {nombre_oficial} ({cuadro_oficial}) en {periodo_req}. "
                    f"El rango disponible en BCEData para esta serie es {rango_disp}. "
                    "PROHIBIDO estimar, interpolar, deducir o inventar cifras."
                )
            }
        s_tail = s.tail(MAX_FILAS)
        out_serie = {
            "indicador": info_meta.get("indicador", a["indicador"]),
            "nombre_serie": nombre_oficial,
            "clave": resolved_key,
            "cuadro": cuadro_oficial,
            "ruta": info_meta.get("ruta", ""),
            "unidad": info_meta.get("unidad", ""),
            "frecuencia": info_meta.get("frecuencia", ""),
            "transformacion_aplicada": trans,
            "agregacion_aplicada": agregacion,
            "rango_oficial_disponible_bcedata": rango_disp,
            "desde": _fmt_idx(s.index[0]),
            "hasta": _fmt_idx(s.index[-1]),
            "primera": {"periodo": _fmt_idx(s.index[0]), "valor": round(float(s.iloc[0]), 4)},
            "ultima": {"periodo": _fmt_idx(s.index[-1]), "valor": round(float(s.iloc[-1]), 4)},
            "media": round(float(s.mean()), 4),
            "total_filas": len(s),
            "mostrando_ultimas": min(len(s), MAX_FILAS),
            "valores_por_periodo": {_fmt_idx(i): round(float(v), 4) for i, v in s_tail.items()},
            "datos": _filas(s_tail)
        }
        if trans == "nivel" and len(s_full) > 1:
            s_var = (s_full.pct_change() * 100.0).dropna()
            if a.get("desde"):
                try:
                    s_var = s_var[s_var.index >= pd.Timestamp(a["desde"])]
                except Exception:
                    pass
            if a.get("hasta"):
                try:
                    s_var = s_var[s_var.index <= pd.Timestamp(a["hasta"])]
                except Exception:
                    pass
            if not s_var.empty:
                out_serie["variacion_porcentual_por_periodo"] = {
                    _fmt_idx(i): round(float(v), 4) for i, v in s_var.tail(MAX_FILAS).items()
                }
        return out_serie

    if nombre_tool == "estadisticas":
        resolved_key = _resolver(ctx, a["indicador"])
        _, info_meta = ctx["cargar"](resolved_key)
        s_full = _serie(ctx, resolved_key, trans)
        s = _serie(ctx, resolved_key, trans, a.get("desde"), a.get("hasta"))
        rango_disp = f"{_fmt_idx(s_full.index[0])} a {_fmt_idx(s_full.index[-1])}" if not s_full.empty else "Sin datos"
        nombre_oficial = info_meta.get("nombre_serie", info_meta.get("indicador", a["indicador"]))
        cuadro_oficial = info_meta.get("cuadro", "")
        if s.empty:
            periodo_req = f"{a.get('desde', '')} a {a.get('hasta', '')}".strip(" a") or "el período solicitado"
            return {
                "indicador": info_meta.get("indicador", a["indicador"]),
                "nombre_serie": nombre_oficial,
                "clave": resolved_key,
                "cuadro": cuadro_oficial,
                "ruta": info_meta.get("ruta", ""),
                "unidad": info_meta.get("unidad", ""),
                "frecuencia": info_meta.get("frecuencia", ""),
                "rango_oficial_disponible_bcedata": rango_disp,
                "error": f"No existen datos disponibles en BCEData para {nombre_oficial} en {periodo_req}. Rango disponible: {rango_disp}."
            }
        nivel = _serie(ctx, resolved_key, "nivel", a.get("desde"), a.get("hasta"))
        out = {
            "indicador": info_meta.get("indicador", a["indicador"]),
            "nombre_serie": nombre_oficial,
            "clave": resolved_key,
            "cuadro": cuadro_oficial,
            "ruta": info_meta.get("ruta", ""),
            "unidad": info_meta.get("unidad", ""),
            "frecuencia": info_meta.get("frecuencia", ""),
            "transformacion_aplicada": trans,
            "rango_oficial_disponible_bcedata": rango_disp,
            "observaciones": len(s),
            "primera": {"fecha": _fmt_idx(s.index[0]), "valor": round(float(s.iloc[0]), 4)},
            "ultima": {"fecha": _fmt_idx(s.index[-1]), "valor": round(float(s.iloc[-1]), 4)},
            "media": round(float(s.mean()), 4),
            "mediana": round(float(s.median()), 4),
            "maximo": {"fecha": _fmt_idx(s.idxmax()), "valor": round(float(s.max()), 4)},
            "minimo": {"fecha": _fmt_idx(s.idxmin()), "valor": round(float(s.min()), 4)},
            "valores_por_periodo": {_fmt_idx(i): round(float(v), 4) for i, v in s.tail(MAX_FILAS).items()},
        }
        if len(nivel) > 1 and nivel.iloc[0] != 0:
            out["variacion_acumulada_pct_del_nivel"] = round(float(nivel.iloc[-1] / nivel.iloc[0] - 1) * 100, 4)
            out["variacion_promedio_por_periodo_pct"] = round(float(nivel.pct_change().mean() * 100), 6)
        return out

    if nombre_tool == "ranking":
        resolved_key = _resolver(ctx, a["indicador"])
        _, info_meta = ctx["cargar"](resolved_key)
        s = agregar_anual(
            _serie(ctx, resolved_key, trans, a.get("desde"), a.get("hasta")),
            a.get("agregacion", "ninguna")
        )
        s = s.sort_values(ascending=(a.get("orden", "desc") == "asc")).head(int(a.get("n", 5)))
        return {
            "indicador": info_meta.get("indicador", a["indicador"]),
            "nombre_serie": info_meta.get("nombre_serie", info_meta.get("indicador", a["indicador"])),
            "clave": resolved_key,
            "cuadro": info_meta.get("cuadro", ""),
            "ruta": info_meta.get("ruta", ""),
            "unidad": info_meta.get("unidad", ""),
            "frecuencia": info_meta.get("frecuencia", ""),
            "transformacion_aplicada": trans,
            "agregacion_aplicada": a.get("agregacion", "ninguna"),
            "orden": a.get("orden", "desc"),
            "valores_por_periodo": {_fmt_idx(i): round(float(v), 4) for i, v in s.items()},
            "ranking": _filas(s)
        }

    if nombre_tool == "comparar":
        tabla = {}
        metadatos = {}
        for n in a["indicadores"]:
            resolved_key = _resolver(ctx, n)
            _, info_meta = ctx["cargar"](resolved_key)
            s = agregar_anual(_serie(ctx, resolved_key, trans), a.get("agregacion", "suma_anual"))
            tabla[n] = {int(y): (round(float(s[y]), 4) if y in s.index else None) for y in a["anios"]}
            metadatos[n] = {
                "nombre_serie": info_meta.get("nombre_serie", info_meta.get("indicador", n)),
                "clave": resolved_key,
                "cuadro": info_meta.get("cuadro", ""),
                "ruta": info_meta.get("ruta", ""),
                "unidad": info_meta.get("unidad", ""),
                "frecuencia": info_meta.get("frecuencia", "")
            }
        return {"metadatos_series": metadatos, "valores_por_periodo": tabla}

    if nombre_tool == "operar_serie_unica":
        id_s = a.get("id_serie", "")
        op_s = a.get("operacion", "resumen_estadistico_completo")
        if normalize_text(op_s).replace(" ", "_") in ("buscar_series", "buscar_indicador", "listar_series"):
            res_busq = ejecutar("buscar_indicador", {"consulta": id_s}, ctx)
            n_max = max(1, min(int(a.get("n") or 20), 35))
            lista_b = res_busq[:n_max] if isinstance(res_busq, list) else []
            if not lista_b:
                return {
                    "status": "sin_datos",
                    "operacion": "buscar_series",
                    "series_consultadas": {"nombre": str(id_s)},
                    "valores_usados": {},
                    "resultado": None,
                    "mensaje_error": f"No existen series en BCEData para '{id_s}'."
                }
            vals_b = {
                f"{it.get('nombre')} [{it.get('indicador')}]": {str(it.get("ultimo_periodo", "")): it.get("ultimo_valor")}
                for it in lista_b
            }
            return {
                "status": "ok",
                "operacion": "buscar_series",
                "series_consultadas": lista_b,
                "valores_usados": vals_b,
                "resultado": {"total_encontradas": len(lista_b), "series": lista_b},
                "mensaje_error": None
            }
        return despachar_serie_unica(
            id_serie=id_s,
            operacion=op_s,
            p_inicio=a.get("p_inicio"),
            p_fin=a.get("p_fin"),
            desde=a.get("desde"),
            hasta=a.get("hasta"),
            ventana=int(a.get("ventana") or 12),
            metodo=a.get("metodo"),
            n=int(a.get("n") or 5),
            orden=a.get("orden") or "desc",
        )

    if nombre_tool == "operar_dos_series":
        return despachar_dos_series(
            id_serie_a=a.get("id_serie_a", ""),
            id_serie_b=a.get("id_serie_b", ""),
            operacion=a.get("operacion", "saldo_o_brecha"),
            p_inicio=a.get("p_inicio"),
            p_fin=a.get("p_fin"),
            desde=a.get("desde"),
            hasta=a.get("hasta"),
            periodo_base=a.get("periodo_base"),
            rezago=int(a.get("rezago") or 0),
        )

    if nombre_tool == "operar_multiserie":
        return despachar_multiserie(
            ids_series=a.get("ids_series") or [],
            operacion=a.get("operacion", "indice_base_100"),
            periodo_base=a.get("periodo_base"),
            periodo=a.get("periodo"),
        )

    if nombre_tool == "comparar_tramos_temporales":
        return despachar_tramos_temporales(
            id_serie=a.get("id_serie", ""),
            rangos_json=a.get("rangos_json", ""),
            metodos=a.get("metodos"),
        )

    return {"error": f"Herramienta desconocida: {nombre_tool}"}


# ----------------------------------------------------------------------------
# 4 Herramientas Agrupadas para Gemini (optimizadas en tokens de entrada)
# ----------------------------------------------------------------------------
def _correr(nombre: str, **args) -> dict:
    args = {k: v for k, v in args.items() if v not in ("", None)}
    registro = {"herramienta": nombre, "argumentos": args}
    LLAMADAS.append(registro)
    try:
        res = ejecutar(nombre, args, _CTX)
        salida = res if isinstance(res, dict) else {"resultado": res}
    except Exception as e:
        salida = {"error": str(e)}
    registro["retorno"] = salida
    return salida


def operar_serie_unica(
    id_serie: str,
    operacion: str = "resumen_estadistico_completo",
    p_inicio: str = "",
    p_fin: str = "",
    desde: str = "",
    hasta: str = "",
    ventana: int = 12,
    metodo: str = "",
    n: int = 5,
    orden: str = "desc",
) -> dict:
    """Analiza 1 serie de BCEData (o busca familias con operacion='buscar_series').
    operacion: 'diferencia_entre_periodos', 'diferencia_periodo_anterior', 'diferencia_interanual',
    'variacion_porcentual_entre_periodos', 'variacion_periodo_anterior', 'variacion_interanual',
    'variacion_acumulada_anio', 'variacion_anualizada', 'tasa_crecimiento_compuesto_anual',
    'aceleracion_desaceleracion', 'acumulado_anio_corrido', 'suma_movil', 'promedio_movil',
    'agregar_frecuencia' (metodo: 'suma','promedio','ultimo','primero'),
    'resumen_estadistico_completo', 'ranking_periodos', 'rachas_y_distancia_extremos',
    'volatilidad_movil', 'detectar_atipicos', 'perfil_estacional_por_mes', 'buscar_series'.
    p_inicio, p_fin, desde, hasta: 'YYYY', 'YYYY-MM' o 'YYYY-MM-DD'."""
    return _correr(
        "operar_serie_unica",
        id_serie=id_serie,
        operacion=operacion,
        p_inicio=p_inicio,
        p_fin=p_fin,
        desde=desde,
        hasta=hasta,
        ventana=ventana,
        metodo=metodo,
        n=n,
        orden=orden,
    )


def operar_dos_series(
    id_serie_a: str,
    id_serie_b: str,
    operacion: str = "saldo_o_brecha",
    p_inicio: str = "",
    p_fin: str = "",
    desde: str = "",
    hasta: str = "",
    periodo_base: str = "",
    rezago: int = 0,
) -> dict:
    """Calcula operaciones entre 2 series (A y B) de BCEData.
    operacion: 'saldo_o_brecha' (A-B), 'ratio_entre_series' (A/B), 'participacion_porcentual' (A/B*100),
    'contribucion_al_crecimiento', 'deflactar_serie' (A nominal con índice B),
    'deflactor_implicito' (A nominal / B real * 100), 'correlacion_entre_series', 'elasticidad_arco'."""
    return _correr(
        "operar_dos_series",
        id_serie_a=id_serie_a,
        id_serie_b=id_serie_b,
        operacion=operacion,
        p_inicio=p_inicio,
        p_fin=p_fin,
        desde=desde,
        hasta=hasta,
        periodo_base=periodo_base,
        rezago=rezago,
    )


def operar_multiserie(
    ids_series: list[str],
    operacion: str = "indice_base_100",
    periodo_base: str = "",
    periodo: str = "",
) -> dict:
    """Opera sobre múltiples series de BCEData.
    operacion: 'indice_base_100' (en periodo_base) o 'indice_concentracion_hhi' (en periodo)."""
    return _correr(
        "operar_multiserie",
        ids_series=ids_series,
        operacion=operacion,
        periodo_base=periodo_base,
        periodo=periodo,
    )


def comparar_tramos_temporales(
    id_serie: str,
    rangos_json: str,
    metodos: Optional[list[str]] = None,
) -> dict:
    """Compara subperíodos (gobiernos, décadas, ciclos) de id_serie.
    rangos_json: '[{\"nombre\":\"2007-2017\",\"desde\":\"2007\",\"hasta\":\"2017\"}]' o '2007-2017, 2018-2024'."""
    return _correr(
        "comparar_tramos_temporales",
        id_serie=id_serie,
        rangos_json=rangos_json,
        metodos=metodos,
    )


def listar_indicadores() -> dict:
    """Lista los indicadores disponibles en el sistema con su unidad, frecuencia, cuadro oficial y rango de fechas."""
    return _correr("listar_indicadores")


def buscar_series(consulta: str) -> dict:
    """Busca series en BCEData por nombre o sigla (ej. 'exportaciones totales', 'IPX', 'ITER', 'PIB').
    Devuelve lista con campo 'id' (usar ese 'id' exacto en operar_serie_unica / operar_dos_series), 'nombre', 'frecuencia', 'unidad' y 'cuadro'."""
    res = _correr("buscar_series", consulta=consulta)
    if isinstance(res, dict) and "resultado" in res and isinstance(res["resultado"], list):
        lista = res["resultado"]
        return {"status": "ok", "operacion": "buscar_series", "total_encontradas": len(lista), "series": lista}
    return res


def buscar_indicador(consulta: str) -> dict:
    """Alias de buscar_series."""
    return buscar_series(consulta=consulta)


def consultar_serie(
    indicador: str,
    transformacion: str = "nivel",
    agregacion: str = "ninguna",
    desde: str = "",
    hasta: str = ""
) -> dict:
    """Devuelve valores históricos de un indicador macroeconómico (máx. 80 filas, las más recientes).
    indicador: nombre exacto del indicador (ej: 'Inflación Anual (IPC)', 'Exportaciones Petroleras (FOB)', 'Petróleo WTI').
    transformacion: 'nivel', 'var_periodo' (% vs período anterior) o 'var_interanual' (% vs mismo período del año anterior).
    agregacion: 'ninguna', 'promedio_anual', 'fin_anual', 'suma_anual' o 'max_anual'.
    desde, hasta: fechas YYYY-MM-DD opcionales."""
    return _correr(
        "consultar_serie", indicador=indicador, transformacion=transformacion,
        agregacion=agregacion, desde=desde, hasta=hasta
    )


def estadisticas(indicador: str, transformacion: str = "nivel", desde: str = "", hasta: str = "") -> dict:
    """Calcula primer y último valor, media, mediana, máximo y mínimo (con fechas exactas) de un indicador en un rango.
    transformacion: 'nivel', 'var_periodo' o 'var_interanual'. desde, hasta: fechas YYYY-MM-DD opcionales."""
    return _correr("estadisticas", indicador=indicador, transformacion=transformacion, desde=desde, hasta=hasta)


def ranking(
    indicador: str,
    transformacion: str = "nivel",
    agregacion: str = "ninguna",
    n: int = 5,
    orden: str = "desc",
    desde: str = "",
    hasta: str = ""
) -> dict:
    """Ordena períodos o años por valor. Sirve para preguntas como 'cuál fue el año con mayor o menor X'.
    orden: 'desc' (mayor primero) o 'asc' (menor primero).
    Para inflación anual usar indicador='Inflación Anual (IPC)' o transformacion='var_interanual' y agregacion='fin_anual'."""
    return _correr(
        "ranking", indicador=indicador, transformacion=transformacion,
        agregacion=agregacion, n=n, orden=orden, desde=desde, hasta=hasta
    )


def comparar(
    indicadores: list[str],
    anios: list[int],
    transformacion: str = "nivel",
    agregacion: str = "suma_anual"
) -> dict:
    """Tabla comparativa de uno o más indicadores para varios años (ej. exportaciones vs importaciones).
    agregacion: 'suma_anual', 'promedio_anual', 'fin_anual' o 'max_anual'."""
    return _correr("comparar", indicadores=indicadores, anios=anios, transformacion=transformacion, agregacion=agregacion)


MENSAJE_FUERA_DE_DOMINIO = (
    "Soy un agente especializado únicamente en información macroeconómica y datos oficiales del Banco Central del Ecuador (BCEData)."
)

_PATRONES_FUERA_DOMINIO = (
    r"\bcapital de\b",
    r"\bquien gano el mundial\b",
    r"\bpartido de futbol\b",
    r"\breceta de\b",
    r"\bcomo cocinar\b",
    r"\bcomo preparar\b",
    r"\bcuenta un chiste\b",
    r"\bescribe un poema\b",
    r"\bcancion de\b",
    r"\bpelicula\b",
    r"\bhoroscopo\b",
    r"\bsigno zodiacal\b",
    r"\bsistema solar\b",
    r"\bcuantos planetas\b",
    r"\bdistancia a la luna\b",
    r"\bquien descubrio\b",
    r"\bquien invento\b",
    r"\btraduce al\b",
    r"\bpronostico del tiempo\b",
    r"\bclima en\b",
    r"\bsintomas de\b",
)

_TERMINOS_DOMINIO_ECONOMICO = (
    "econom", "macroeconom", "microeconom", "finanz", "financ", "fiscal", "monetari", "cambiari",
    "dolariza", "inflaci", "deflaci", "ipc", "ipp", "ipx", "ipm", "ivx", "iqx", "iti", "iter", "tcr",
    "pib", "vab", "fbkf", "producto interno", "valor agregado", "crecimiento", "recesion", "estagflacion",
    "phillips", "desempleo", "empleo", "subempleo", "laboral", "salario", "sueldo", "remuneracion",
    "canasta", "pobreza", "consumo", "inversion", "ahorro", "gasto", "presupuesto", "deficit", "superavit",
    "deuda", "bono", "embi", "riesgo pais", "tasa", "interes", "activa", "pasiva", "credito", "cartera",
    "deposito", "liquidez", "m1", "m2", "oferta monetaria", "masa monetaria", "reserva", "rin", "divisa",
    "balanza", "comercial", "pagos", "cuenta corriente", "exportac", "importac", "fob", "cif", "arancel",
    "aduana", "terminos de intercambio", "tipo de cambio", "devaluacion", "apreciacion", "depreciacion",
    "petroleo", "crudo", "wti", "oriente", "napo", "derivado", "combustible", "barril", "banano", "platano",
    "camaron", "cacao", "flor", "flores", "rosa", "atun", "pesca", "pescado", "cobre", "oro", "mineria",
    "minero", "cafe", "madera", "brocoli", "pitahaya", "fruta", "manufactura", "construccion", "agricultura",
    "comercio", "remesa", "recaudacion", "impuesto", "iva", "renta", "sri", "bce", "bcedata", "banco central",
    "cuadro", "serie", "indicador", "estadistic", "coyuntura", "hito", "gobierno", "presidenc",
    "administracion", "correa", "moreno", "lasso", "noboa", "mahuad", "duran ballen", "palacio", "gutierrez",
    "bucaram", "febres cordero", "roldos", "hurtado", "borja", "feriado bancario", "sucre", "dolar", "usd",
    "banca", "banco", "cooperativa", "mutualista", "sistema financiero", "sector real", "sector externo",
    "sector publico", "spnf", "pge", "precio", "valor", "volumen", "ponderacion", "trimestr", "anual", "mensual",
    "produccion", "cemento", "confianza", "icc", "expectativa", "industria", "inventario", "despacho",
    "ingreso", "egreso", "activo", "pasivo", "patrimonio", "morosidad", "operacion"
)

_PAISES_EXTRANJEROS = (
    "colombia", "peru", "argentina", "chile", "mexico", "espana", "francia", "alemania",
    "italia", "japon", "china", "rusia", "brasil", "venezuela", "bolivia", "paraguay",
    "uruguay", "estados unidos", "canada", "reino unido", "india", "australia"
)


def _es_consulta_fuera_de_dominio(pregunta: str, historial: Optional[list] = None) -> bool:
    """
    Evalúa si la pregunta está fuera del dominio de la economía del Ecuador, variables macroeconómicas
    y datos oficiales de BCEData.
    """
    p = normalize_text(pregunta)
    if not p:
        return False

    # 1. Rechazo directo de patrones de trivia, geografía general (ej. '¿Cuál es la capital de Colombia?'), etc.
    for pat in _PATRONES_FUERA_DOMINIO:
        if re.search(pat, p):
            return True

    # 2. Si pregunta por otro país sin relación con comercio exterior, tipo de cambio bilateral (ITER) o Ecuador
    menciona_pais_ext = any(re.search(rf"\b{pais}\b", p) for pais in _PAISES_EXTRANJEROS)
    menciona_ecuador_o_bilateral = any(
        k in p for k in ("ecuador", "ecuatorian", "iter", "tipo de cambio", "bilateral", "exportac", "importac", "balanza", "comercio", "bce")
    )
    if menciona_pais_ext and not menciona_ecuador_o_bilateral:
        return True

    # 3. Verificar si contiene al menos un término del dominio económico / macroeconómico / coyuntura nacional
    tiene_termino_economico = any(t in p for t in _TERMINOS_DOMINIO_ECONOMICO)
    if tiene_termino_economico:
        return False

    # 4. Permitir repreguntas contextuales cortas (ej. '¿y en 2024?', '¿cuál fue el promedio?') si hay historial económico
    if historial and len(p.split()) <= 7:
        if re.search(r"\b(19\d\d|20\d\d)\b", p) or any(
            w in p for w in ("promedio", "media", "maximo", "minimo", "mayor", "menor", "compar", "grafic", "tabla", "detalle")
        ):
            return False

    return True


def sistema(nombres: list) -> str:
    """Prompt de sistema con delimitación estricta de dominio, grounding exclusivo en BCEData,
    manejo estricto de datos vacíos, reglas metodológicas de Cuentas Nacionales (PIB vs. VAB) y resolución de familias."""
    return (
        "Eres un agente especializado exclusivamente en información macroeconómica, coyuntura económica nacional "
        "y datos oficiales del Banco Central del Ecuador (BCEData). "
        f"Hoy es {date.today().isoformat()}. Responde en español mediante párrafos y resúmenes narrativos claros, ejecutivos y rigurosos.\n\n"
        "REGLAS OBLIGATORIAS E INQUEBRANTABLES:\n"
        "1. DELIMITACIÓN ESTRICTA DE DOMINIO (GUARDRAILS TEMÁTICOS):\n"
        "   - Responde ÚNICAMENTE consultas relacionadas con la economía del Ecuador, variables macroeconómicas y coyuntura "
        "económica nacional (incluyendo análisis o resúmenes de hitos económicos de gobiernos del Ecuador sustentados en indicadores macroeconómicos de BCEData).\n"
        "   - Si la pregunta trata sobre cultura general, geografía, capitales de países (ej. '¿Cuál es la capital de Colombia?'), "
        "deportes, trivia, economía interna de otros países sin relación bilateral con Ecuador u otros temas ajenos a la economía ecuatoriana, "
        "rechaza la solicitud de inmediato respondiendo ÚNICAMENTE con esta frase exacta:\n"
        f"   \"{MENSAJE_FUERA_DE_DOMINIO}\"\n\n"
        "2. CERO ALUCINACIONES, VERIFICACIÓN PREVIA OBLIGATORIA DE IDs Y AUTOCORRECCIÓN:\n"
        "   - PROHIBICIÓN DE ADIVINAR IDs NUMÉRICOS: está ESTRICTAMENTE PROHIBIDO adivinar o usar de memoria códigos numéricos de series "
        "(como `'11709'`, `'132'`, `'71'`, etc.). Ningún código numérico suelto es un ID válido en BCEData.\n"
        "   - VERIFICACIÓN PREVIA DE IDs Y FRECUENCIA: antes de invocar `operar_serie_unica`, `operar_dos_series` o `operar_multiserie`, "
        "debes obtener los identificadores exactos (`id`) desde `buscar_series` (o usando `operar_serie_unica(..., operacion='buscar_series')` o el nombre exacto del catálogo curado) "
        "y confirmar que la `frecuencia` de ambas series sea compatible (por ejemplo, ambas `Mensual` para deflactar exportaciones mensuales FOB con el IPX mensual: "
        "`id_serie_a='Exportaciones Totales (FOB)'` e `id_serie_b='Índice de Precios de Exportación: Total (IPX)'`).\n"
        "   - AUTOCORRECCIÓN OBLIGATORIA ANTE 'SERIE NO ENCONTRADA': si una herramienta devuelve `status=\"sin_datos\"` con mensaje de "
        "`\"Serie '...' no encontrada\"`, NO debes rendirte ni afirmar que la operación no es posible. Debes llamar inmediatamente a `buscar_series` "
        "con términos más amplios o alternativos (ej. `\"exportaciones totales\"` e `\"indice de precios de exportaciones\"` / `\"IPX\"`), "
        "extraer los valores reales del campo `id` del retorno y reintentar la operación (ej. `operar_dos_series(..., operacion=\"deflactar_serie\")`).\n"
        "   - DELEGACIÓN DE CÁLCULOS: todo cálculo numérico debe ejecutarse con `operar_serie_unica`, `operar_dos_series`, `operar_multiserie` o `comparar_tramos_temporales`. "
        "Cita textualmente los valores de `resultado` y `valores_usados`. Si `status != \"ok\"` por falta real de un período (`\"periodo_faltante\"`) o bloqueo metodológico (`\"error_metodologico\"`), "
        "reporta `mensaje_error` sin inventar ni interpolar cifras.\n"
        "   - Verificación ante correcciones del usuario: si el usuario cuestiona o corrige una cifra en el chat, vuelve a consultar la herramienta correspondiente para verificar contra BCEData antes de confirmar el dato.\n\n"
        "3. REGLAS METODOLÓGICAS DE CUENTAS NACIONALES (PIB VS. VAB Y FRECUENCIA ANUAL):\n"
        "   - Crecimiento y valor anual del PIB: cuando el usuario pregunte por el crecimiento o valor anual del PIB (sin pedir explícitamente trimestres), "
        "prioriza SIEMPRE las series de **Cuentas Nacionales Anuales** del **Cuadro 90 (4.3.1 Producto Interno Bruto: Enfoque del Gasto)** "
        "o del **Cuadro 93 (4.3.4 Principales Agregados Macroeconómicos)** antes que el PIB Trimestral (Cuadro 95):\n"
        "     * Para crecimiento anual del PIB real: usa `'Crecimiento Anual del PIB Real (Cuadro 90)'` (unidad: `Contribución a la variación porcentual`, Cuadro 90) "
        "o la variación de `'Producto Interno Bruto (PIB) Real Anual (Volúmenes Encadenados 2018=100)'`.\n"
        "     * Para nivel del PIB real anual: usa `'Producto Interno Bruto (PIB) Real Anual (Volúmenes Encadenados 2018=100)'` (Cuadro 90, volúmenes encadenados 2018=100).\n"
        "     * Para nivel del PIB nominal anual: usa `'Producto Interno Bruto (PIB) Nominal Anual (Precios Corrientes)'` (Cuadro 90 o Cuadro 93, precios corrientes en Millones de USD).\n"
        "   - Prohibición de promediar tasas trimestrales: NUNCA promedies ni sumes la variación de los 4 trimestres del Cuadro 95 para reportar el crecimiento anual del PIB.\n"
        "   - Diferenciación estricta entre VAB y PIB: el **VAB Total** (Valor Agregado Bruto, Cuadro 91 / 4.3.2 *Enfoque de la Producción* o Cuadro 92) "
        "NO es sinónimo de PIB (PIB = VAB Total + Otros elementos del PIB / Impuestos netos sobre los productos). "
        "NUNCA presentes el VAB Total como si fuera el PIB total de la economía.\n\n"
        "4. COBERTURA COMPLETA DE FAMILIAS DE SERIES Y PRECISIÓN EN COINCIDENCIA EXACTA:\n"
        "   - Familias completas de indicadores: cuando el usuario pregunte por una categoría o grupo (por ejemplo, 'índices de precios de exportación' / IPX, "
        "'índices de precios de importación' / IPM, o 'índices de tipo de cambio real'), NO te limites a una sola serie por defecto (como petróleo). "
        "Invoca buscar_indicador, lista y consulta todas las series disponibles relacionadas en BCEData y presenta el desglose completo de series encontradas antes de resumir.\n"
        "   - Coincidencia exacta de siglas y términos específicos: cuando el usuario solicite un indicador específico o agregado "
        "(por ejemplo, 'ITER efectivo', 'ITER' o 'Índice de Tipo de Cambio Efectivo Real'), prioriza la coincidencia exacta de la serie global/agregada "
        "('Índice de Tipo de Cambio Efectivo Real (ITER)' / 'EFECTIVO REAL' del Cuadro 6) y EVITA devolver series bilaterales de países individuales "
        "(como 'Perú', 'Colombia', etc.) salvo que el usuario lo pida explícitamente.\n"
        "   - Verifica siempre el nombre completo oficial de la serie, su ruta, el cuadro oficial de BCEData, la unidad de medida y el período exacto antes de responder.\n\n"
        "Indicadores destacados en el catálogo base (además de las +6,000 series accesibles con buscar_indicador): "
        + "; ".join(nombres) + "."
    )


def _modelos(client) -> list:
    """
    Modelos 'flash' disponibles hoy en la API de Google (los nombres cambian seguido), más nuevos primero.
    Implementa la misma lógica de descubrimiento dinámico de la autora de Macro Argentina,
    con respaldo de modelos estables para evitar cortes de búsqueda por cuota o saturación.
    """
    modelos_candidatos = []
    try:
        nombres = {
            m.name.replace("models/", "") for m in client.models.list()
            if "flash" in m.name.lower()
            and "generateContent" in (getattr(m, "supported_actions", None) or [])
            and not any(x in m.name.lower() for x in EXCLUIR)
        }
        if nombres:
            modelos_candidatos = sorted(list(nombres), reverse=True)
    except Exception:
        pass

    # Respaldo en cascada de modelos Flash oficiales (de más reciente a más ligero)
    respaldo = ["gemini-2.5-flash", "gemini-2.0-flash", "gemini-1.5-flash", "gemini-flash-latest", "gemini-1.5-flash-8b"]
    for r in respaldo:
        if r not in modelos_candidatos:
            modelos_candidatos.append(r)

    return modelos_candidatos[:6]


# ----------------------------------------------------------------------------
# Fallback determinista local en Python (si no hay clave o fallan los LLMs)
# ----------------------------------------------------------------------------
def _extraer_fecha_consulta(norm: str) -> Dict[str, Any]:
    """Extrae año, trimestre y mes desde texto normalizado."""
    m_anio = re.search(r'\b(19\d\d|20\d\d)\b', norm)
    anio = int(m_anio.group(1)) if m_anio else None

    trimestre = None
    if any(k in norm for k in ["primer trimest", "1er trimest", "primer trismest", "i trimest", "1t", "t1", "q1"]):
        trimestre = "I"
    elif any(k in norm for k in ["segundo trimest", "2do trimest", "segundo trismest", "ii trimest", "2t", "t2", "q2"]):
        trimestre = "II"
    elif any(k in norm for k in ["tercer trimest", "3er trimest", "tercer trismest", "iii trimest", "3t", "t3", "q3"]):
        trimestre = "III"
    elif any(k in norm for k in ["cuarto trimest", "4to trimest", "cuarto trismest", "iv trimest", "4t", "t4", "q4"]):
        trimestre = "IV"

    meses = {
        "enero": 1, "febrero": 2, "marzo": 3, "abril": 4, "mayo": 5, "junio": 6,
        "julio": 7, "agosto": 8, "septiembre": 9, "setiembre": 9, "octubre": 10,
        "noviembre": 11, "diciembre": 12
    }
    mes = None
    for m_nom, m_num in meses.items():
        if m_nom in norm:
            mes = m_num
            break

    return {"anio": anio, "trimestre": trimestre, "mes": mes}


def _identificar_indicador(norm: str, ctx: dict) -> Optional[str]:
    """Identifica el indicador más relevante del catálogo según la pregunta."""
    # 0. Si menciona rubros específicos que están en los 81 cuadros del portal pero no en el catálogo base,
    # o si pide una familia completa (ej. 'ipx', 'indices de precios de exportacion' sin especificar solo petróleo),
    # retornar None para que el procesador de familias o el buscador en vivo del portal resuelva todas las series.
    terminos_portal_especificos = (
        "cacao", "flor", "flores", "atun", "pescado", "enlatado", "oro", "mineria", "minero",
        "cafe", "madera", "remesa", "desempleo", "subempleo", "salario", "recaudacion", "iva",
        "impuesto", "construccion", "manufactura", "agricultura", "vehiculo", "combustible",
        "cobre", "pitahaya", "brocoli", "rosa", "rosas", "cemento", "despacho", "confianza",
        "icc", "expectativa", "vab", "valor agregado", "ipp", "productor"
    )
    if any(re.search(rf'\b{t}', norm) for t in terminos_portal_especificos):
        return None

    # Si pregunta por la familia general de IPX o IPM (sin especificar únicamente petróleo), dejar que el manejador de familias liste todas las series
    es_familia_ipx = (
        ("ipx" in norm or "precio de exportac" in norm or "precios de exportac" in norm or "precios exportac" in norm)
        and not any(w in norm for w in ("petroleo", "crudo", "wti", "oriente", "napo"))
    )
    if es_familia_ipx:
        return None

    es_familia_ipm = ("ipm" in norm or "precio de importac" in norm or "precios de importac" in norm or "precios importac" in norm)
    if es_familia_ipm:
        return None

    # Coincidencia exacta de ITER / Índice de Tipo de Cambio Efectivo Real (Cuadro 6)
    if any(k in norm for k in ("iter", "tipo de cambio", "cambio efectivo", "cambio real", "tcr")):
        # Si menciona un país bilateral específico o pide todos los bilaterales, delegar al manejador de Cuadro 6
        if any(pais in norm for pais in _PAISES_BILATERALES_ITER) or "bilateral" in norm or "indices de tipo de cambio" in norm:
            return None
        return "Índice de Tipo de Cambio Efectivo Real (ITER)"

    # 1. Reglas específicas prioritarias (evitan que 'exportaciones' genéricas tapen banano o petróleo)
    if ("exportac" in norm or "venta" in norm or "fob" in norm) and ("petroleo" in norm or "crudo" in norm or "petroler" in norm) and "ipx" not in norm and "indice" not in norm:
        return "Exportaciones Petroleras (FOB)"
    if "banano" in norm or "platano" in norm:
        return "Exportaciones de Banano y Plátano (FOB)"
    if "camaron" in norm:
        return "Exportaciones de Camarón (FOB)"
    if "no petrolera" in norm:
        return "Exportaciones No Petroleras (FOB)"
    if ("precio" in norm or "cotizacion" in norm or "wti" in norm or "barril" in norm) and ("petroleo" in norm or "crudo" in norm) and "ipx" not in norm and "indice" not in norm:
        return "Petróleo WTI (Mercado Internacional)"
    if ("ipx" in norm or "indice" in norm) and ("petroleo" in norm or "crudo" in norm):
        return "Índice de Precios de Exportación: Petróleo Crudo (IPX)"
    if any(k in norm for k in ("enfoque del ingreso", "cuadro 92", "4 3 3", "remuneraciones", "excedente bruto", "ingreso mixto", "otros elementos del pib")):
        return None
    if re.search(r'\b(pib|producto interno|crecimiento economico|cuentas nacionales)\b', norm):
        if any(w in norm for w in ("trimestral", "trimestre", "1t", "2t", "3t", "4t", "t1", "t2", "t3", "t4")):
            return "Producto Interno Bruto (PIB) Trimestral"
        if "per capita" in norm or "por habitante" in norm:
            if any(w in norm for w in ("real", "constante", "encadenad", "2018")):
                return "PIB per cápita Real Anual (USD Encadenados 2018=100)"
            return "PIB per cápita Anual (USD Corrientes)"
        if any(w in norm for w in ("crecimiento", "variacion", "tasa")):
            return "Crecimiento Anual del PIB Real (Cuadro 90)"
        if any(w in norm for w in ("real", "constante", "encadenad", "volumen")):
            return "Producto Interno Bruto (PIB) Real Anual (Volúmenes Encadenados 2018=100)"
        if "cuadro 93" in norm or "agregados macroeconomicos" in norm:
            return "Producto Interno Bruto (PIB) Nominal - Principales Agregados (Cuadro 93)"
        return "Producto Interno Bruto (PIB) Nominal Anual (Precios Corrientes)"
    if re.search(r'\b(consumo|gasto de hogares)\b', norm):
        return "Gasto de Consumo Final Hogares (Trimestral)"
    if re.search(r'\b(inversion|fbkf|capital fijo)\b', norm):
        return "Formación Bruta de Capital Fijo (FBKF Trimestral)"
    if re.search(r'\b(inflaci|ipc|costo de vida|precios al consumidor)\b', norm):
        return "Inflación Anual (IPC)"
    if re.search(r'\b(reserva|rin|activos de reserva)\b', norm):
        return "Reservas Internacionales (RI)"
    if re.search(r'\b(liquidez|m2|oferta monetaria)\b', norm):
        return "Liquidez Total (M2)"
    if re.search(r'\b(tasa activa|credito|interes activo)\b', norm):
        return "Tasa Activa Referencial"
    if re.search(r'\b(tasa pasiva|deposito|interes pasivo)\b', norm):
        return "Tasa Pasiva Referencial"
    if re.search(r'\b(balanza comercial|saldo comercial)\b', norm):
        return "Balanza Comercial Total"
    if "deuda" in norm:
        return "Deuda Pública Total"
    if "embi" in norm or "riesgo pais" in norm:
        return "Riesgo País (EMBI+)"
    if "iti" in norm or "terminos de intercambio" in norm:
        return "Índice de Términos de Intercambio (ITI)"

    # 2. Búsqueda por alias o nombre completo en CATALOGO
    candidatos = []
    for k, v in CATALOGO.items():
        k_norm = normalize_text(k)
        aliases = [normalize_text(a) for a in v.get("aliases", [])]

        if k_norm in norm:
            candidatos.append((len(k_norm), k))
            continue

        for a in aliases:
            if not a:
                continue
            if len(a) <= 3:
                # Siglas cortas: coincidencia estricta como palabra completa
                if re.search(rf'\b{re.escape(a)}\b', norm):
                    candidatos.append((len(a), k))
                    break
            else:
                if a in norm:
                    candidatos.append((len(a), k))
                    break

    if candidatos:
        candidatos.sort(key=lambda x: x[0], reverse=True)
        return candidatos[0][1]

    return None


def _identificar_multiples_indicadores(norm: str) -> List[str]:
    """Detecta si el usuario menciona dos o más indicadores para compararlos."""
    encontrados = []
    if ("exportac" in norm and "importac" in norm) or "comercio exterior" in norm:
        encontrados.extend(["Exportaciones Totales (FOB)", "Importaciones Totales (CIF)", "Balanza Comercial Total"])
    if "petrolera" in norm and "no petrolera" in norm:
        encontrados.extend(["Exportaciones Petroleras (FOB)", "Exportaciones No Petroleras (FOB)"])
    if "activa" in norm and "pasiva" in norm:
        encontrados.extend(["Tasa Activa Referencial", "Tasa Pasiva Referencial"])
    if "banano" in norm and "camaron" in norm:
        encontrados.extend(["Exportaciones de Banano y Plátano (FOB)", "Exportaciones de Camarón (FOB)"])
    if "consumo" in norm and ("inversion" in norm or "fbkf" in norm):
        encontrados.extend(["Gasto de Consumo Final Hogares (Trimestral)", "Formación Bruta de Capital Fijo (FBKF Trimestral)"])
    if "deuda externa" in norm and "deuda interna" in norm:
        encontrados.extend(["Deuda Pública Externa", "Deuda Pública Interna"])
    return list(dict.fromkeys(encontrados))


def _formatear_respuesta_serie(
    s: pd.Series,
    nombre_mostrar: str,
    unidad: str,
    cuadro: str,
    p: str,
    anio: Optional[int],
    trimestre: Optional[str],
    mes: Optional[int]
) -> str:
    """Formatea un análisis estadístico completo para cualquier serie (del catálogo o de los 81 cuadros del BCE)."""
    if s.empty:
        periodo_txt = f" en **{anio}**" if anio else ""
        return f"No existen datos disponibles en BCEData para **{nombre_mostrar}** ({cuadro}){periodo_txt}."

    # A. Consulta de Ranking Mayor o Menor
    es_menor = any(w in p for w in ["menor", "mas bajo", "mas baja", "minimo", "minima", "piso", "peor"])
    es_mayor = any(w in p for w in ["mayor", "mas alto", "mas alta", "ranking", "maximo", "maxima", "pico", "top", "record"])
    if es_mayor or es_menor:
        criterio_ag = "fin_anual" if "inflaci" in normalize_text(nombre_mostrar) else "promedio_anual"
        s_anual = agregar_anual(s, criterio_ag)
        orden_asc = True if es_menor and not es_mayor else False
        titulo_rk = "Menor" if orden_asc else "Mayor"
        top = s_anual.sort_values(ascending=orden_asc).head(5)
        filas_txt = "\n".join([f"- **{idx}**: **{val:,.2f} {unidad}**" for idx, val in top.items()])
        return (
            f"### Años con {titulo_rk} {nombre_mostrar} ({cuadro})\n\n"
            f"**Fuente Oficial:** BCE Data ({cuadro} - Banco Central del Ecuador).\n\n"
            f"{filas_txt}\n\n"
            f"- **Último dato oficial ({_fmt_idx(s.index[-1])}):** {s.iloc[-1]:,.2f} {unidad} | **Promedio histórico:** {s.mean():,.2f} {unidad}."
        )

    # B. Consulta con Año específico
    if anio:
        s_anio = s[s.index.year == anio]
        if s_anio.empty:
            return (
                f"### {nombre_mostrar} ({cuadro})\n\n"
                f"No existen datos disponibles en BCEData para **{nombre_mostrar}** en **{anio}**.\n\n"
                f"El rango histórico oficial disponible en **BCEData ({cuadro})** va desde **{_fmt_idx(s.index[0])}** hasta **{_fmt_idx(s.index[-1])}** "
                f"(último valor registrado: **{s.iloc[-1]:,.2f} {unidad}** en **{_fmt_idx(s.index[-1])}**)."
            )

        # Caso con trimestre
        if trimestre:
            q_months = {"I": (1, 2, 3), "II": (4, 5, 6), "III": (7, 8, 9), "IV": (10, 11, 12)}
            meses_q = q_months[trimestre]
            s_target = s_anio[s_anio.index.month.isin(meses_q)]
            val_target = s_target.mean() if not s_target.empty else None

            promedio_anio = s_anio.mean()
            resp = f"### {nombre_mostrar} ({cuadro})\n\n"
            if val_target is not None:
                resp += f"- **{trimestre} Trimestre de {anio} ({anio}-{trimestre}):** **{val_target:,.2f} {unidad}**.\n"
            else:
                resp += f"- No se registra dato individual para el {trimestre} Trimestre de {anio}.\n"

            resp += f"- **Promedio del año {anio}:** **{promedio_anio:,.2f} {unidad}**.\n\n"
            resp += (
                f"**Detalle del año {anio}:**\n" +
                "\n".join([f"  - {_fmt_idx(d)}: **{v:,.2f} {unidad}**" for d, v in s_anio.items()]) +
                "\n"
            )
            if "per capita" in p and "pib" in p:
                resp += (
                    "\n> ℹ️ **Nota metodológica (BCE Data):** En las Cuentas Nacionales Trimestrales (Cuadro 95), "
                    "el Banco Central publica la tasa de variación porcentual del PIB total. "
                    "Las cifras de **PIB per cápita** (en USD corrientes y constantes) se publican con periodicidad "
                    "**anual** en el Cuadro 90 (Enfoque del Gasto)."
                )
            return resp

        # Caso con mes y año
        if mes:
            s_mes = s_anio[s_anio.index.month == mes]
            if not s_mes.empty:
                val_mes = s_mes.iloc[-1]
                fecha_mes = _fmt_idx(s_mes.index[-1])
                return (
                    f"### {nombre_mostrar} ({cuadro})\n\n"
                    f"**Fuente:** BCE Data ({cuadro} - Banco Central del Ecuador).\n\n"
                    f"- **Valor oficial en {fecha_mes}:** **{val_mes:,.2f} {unidad}**.\n"
                    f"- **Promedio del año {anio}:** {s_anio.mean():,.2f} {unidad}.\n"
                    f"- **Rango en {anio}:** Mínimo {s_anio.min():,.2f} {unidad} | Máximo {s_anio.max():,.2f} {unidad}."
                )

        # Caso año completo
        es_flujo = any(w in normalize_text(nombre_mostrar) for w in ["exportac", "importac", "balanza"])
        extra_suma = f"\n- **Suma acumulada en {anio}:** **{s_anio.sum():,.2f} {unidad}**." if es_flujo and len(s_anio) > 1 else ""
        return (
            f"### {nombre_mostrar} - Año {anio} ({cuadro})\n\n"
            f"**Fuente:** BCE Data ({cuadro} - Banco Central del Ecuador).\n\n"
            f"- **Cierre / Último dato de {anio} ({_fmt_idx(s_anio.index[-1])}):** **{s_anio.iloc[-1]:,.2f} {unidad}**.\n"
            f"- **Promedio en {anio}:** **{s_anio.mean():,.2f} {unidad}**.{extra_suma}\n"
            f"- **Mínimo en {anio}:** {s_anio.min():,.2f} {unidad} | **Máximo en {anio}:** {s_anio.max():,.2f} {unidad}."
        )

    # C. Consulta con Mes pero sin Año (toma el último mes correspondiente disponible)
    if mes and not anio:
        s_mes = s[s.index.month == mes]
        if not s_mes.empty:
            val_mes = s_mes.iloc[-1]
            fecha_mes = _fmt_idx(s_mes.index[-1])
            return (
                f"### {nombre_mostrar} ({cuadro})\n\n"
                f"**Fuente:** BCE Data ({cuadro} - Banco Central del Ecuador).\n\n"
                f"- **Último dato oficial para ese mes ({fecha_mes}):** **{val_mes:,.2f} {unidad}**.\n"
                f"- **Último corte general ({_fmt_idx(s.index[-1])}):** {s.iloc[-1]:,.2f} {unidad}.\n"
                f"- **Promedio histórico:** {s.mean():,.2f} {unidad}."
            )

    # D. Sin fecha específica -> Último dato oficial disponible, resumen narrativo, evolución reciente y estadísticas
    u_val = s.iloc[-1]
    u_fecha = _fmt_idx(s.index[-1])
    p_val = s.iloc[0]
    p_fecha = _fmt_idx(s.index[0])
    ultimos_datos = "\n".join([f"  - **{_fmt_idx(d)}**: {v:,.2f} {unidad}" for d, v in s.tail(5).items()])
    return (
        f"### {nombre_mostrar} ({cuadro})\n\n"
        f"De acuerdo con los registros oficiales de **BCEData ({cuadro} - Banco Central del Ecuador)**, la serie **{nombre_mostrar}** "
        f"(medida en **{unidad}**, con cobertura histórica desde **{p_fecha}** hasta **{u_fecha}**) registra en su último corte oficial "
        f"un valor de **{u_val:,.2f} {unidad}**, frente a un promedio histórico de **{s.mean():,.2f} {unidad}**.\n\n"
        f"- **Último dato oficial disponible:** **{u_val:,.2f} {unidad}** (Corte: **{u_fecha}**).\n"
        f"- **Promedio histórico:** {s.mean():,.2f} {unidad} | **Mediana:** {s.median():,.2f} {unidad}.\n"
        f"- **Rango histórico:** Mínimo **{s.min():,.2f} {unidad}** ({_fmt_idx(s.idxmin())}) | Máximo **{s.max():,.2f} {unidad}** ({_fmt_idx(s.idxmax())}).\n"
        f"- **Total de observaciones:** {len(s)} períodos oficiales registrados.\n\n"
        f"**Evolución reciente (últimos 5 registros en BCEData):**\n{ultimos_datos}"
    )


def _responder_familia_indicadores(p: str, ctx: dict, anio: Optional[int], mes: Optional[int]) -> Optional[str]:
    """
    Maneja consultas sobre familias completas de indicadores (IPX en Cuadros 132 y 134,
    IPM en Cuadros 133 y 134, e ITER / Índices de Tipo de Cambio Real en Cuadro 6)
    garantizando cobertura completa de las series y precisión en coincidencia exacta.
    """
    client_bce = BCEDataClient()

    # 0. Si el usuario pide deflactar una serie (ej. exportaciones con IPX o importaciones con IPM)
    if "deflact" in p:
        if "importac" in p or "ipm" in p:
            id_a = "Importaciones Totales (CIF/FOB)"
            id_b = "Índice de Precios de Importación: Total (IPM)"
        else:
            id_a = "Exportaciones Totales (FOB)"
            id_b = "Índice de Precios de Exportación: Total (IPX)"
        buscar_series(consulta=id_a)
        buscar_series(consulta=id_b)
        d_str = f"{anio}-01" if anio and not mes else (f"{anio}-{mes:02d}" if anio and mes else "")
        h_str = f"{anio}-12" if anio and not mes else (f"{anio}-{mes:02d}" if anio and mes else "")
        res_def = operar_dos_series(id_serie_a=id_a, id_serie_b=id_b, operacion="deflactar_serie", desde=d_str, hasta=h_str)
        if res_def.get("status") == "ok":
            r = res_def["resultado"]
            sc = res_def["series_consultadas"]
            lineas_v = "\n".join([
                f"  - **{per}**: Nominal = **${vals['nominal']:,.2f}** | Índice = **{vals['indice']:,.4f}** | **Real Deflactado = ${vals['real_deflactado']:,.2f}**"
                for per, vals in res_def.get("valores_usados", {}).items()
            ])
            return (
                f"### Deflactación de {sc[0]['nombre']} con {sc[1]['nombre']} — BCEData\n\n"
                f"Se verificaron los identificadores oficiales con frecuencia compatible (**{sc[0]['frecuencia']}**):\n"
                f"- **Serie Nominal (A):** `{sc[0]['clave']}` — **{sc[0]['nombre']}** ({sc[0]['cuadro']}, unidad: `{sc[0]['unidad']}`).\n"
                f"- **Índice Deflactor (B):** `{sc[1]['clave']}` — **{sc[1]['nombre']}** ({sc[1]['cuadro']}, unidad: `{sc[1]['unidad']}`).\n"
                f"- **Fórmula aplicada:** `{r['formula_aplicada']}` sobre **{r['periodos_comunes_alineados']} meses comunes** ({r['desde']} a {r['hasta']}).\n\n"
                f"**Resultados principales:**\n"
                f"- **Último período ({r['ultimo_periodo']}):** Valor Nominal = **${r['valor_nominal_actual']:,.2f} {sc[0]['unidad']}** | "
                f"Índice = **{r['valor_indice_actual']:,.4f}** | **Valor Real Deflactado = ${r['valor_real_actual']:,.2f} {sc[0]['unidad']}**.\n"
                f"- **Promedio del tramo:** Nominal = **${r['promedio_nominal_rango']:,.2f}** | **Real Deflactado = ${r['promedio_real_rango']:,.2f}**.\n\n"
                f"**Detalle de períodos utilizados (`valores_usados`):**\n{lineas_v}"
            )

    # 1. Familia IPX: Índices de Precios de Exportaciones (Cuadro 132 y Cuadro 134)
    es_ipx = (
        any(k in p for k in ("ipx", "precio de exportac", "precios de exportac", "precios exportac", "indice de exportac", "indices de exportac"))
        and not any(w in p for w in ("petroleo", "crudo", "wti", "oriente", "napo"))
    )
    if es_ipx:
        _correr("buscar_indicador", consulta="Índice de precios de exportaciones (IPX)")
        _correr("consultar_serie", indicador="Índice de Precios de Exportación: Total (IPX)")
        series_132 = _extraer_series_de_cuadro(
            client_bce, 132, "Mensual", "Indice",
            "Cuadro 132 (3.5.1 Índices de Precios, Valor y Volumen de Exportaciones por Grupo de Productos)",
            filtro_ruta="Índice de precios de exportaciones"
        )
        series_134 = _extraer_series_de_cuadro(
            client_bce, 134, "Mensual", "Indice",
            "Cuadro 134 (3.5.3 Índices IPX - IPM - ITI)"
        )
        if not series_132:
            return None

        total_ipx = series_132[0]
        corte_ref = total_ipx["ultimo_periodo"]
        val_total = total_ipx["ultimo_valor"]

        lineas_desglose = []
        for s_item in series_132:
            # Si el usuario pidió un año o mes específico, calcular el valor de ese período para cada serie de la familia
            if anio or mes:
                s_pd = _serie(ctx, s_item["clave"], "nivel")
                if anio and mes:
                    sub = s_pd[(s_pd.index.year == anio) & (s_pd.index.month == mes)]
                elif anio:
                    sub = s_pd[s_pd.index.year == anio]
                else:
                    sub = s_pd[s_pd.index.month == mes]
                if not sub.empty:
                    v_disp = f"**{sub.iloc[-1]:,.2f}** (Corte: {_fmt_idx(sub.index[-1])} | Media período: {sub.mean():,.2f})"
                else:
                    v_disp = f"Sin dato en período solicitado (Último oficial: **{s_item['ultimo_valor']:,.2f}** en {s_item['ultimo_periodo']})"
            else:
                v_disp = f"**{s_item['ultimo_valor']:,.2f}** (Corte: {s_item['ultimo_periodo']} | Rango: {s_item['desde']} a {s_item['hasta']})"
            lineas_desglose.append(f"- **{s_item['nombre']}** (*Ruta:* `{s_item['ruta']}`): {v_disp}")

        lineas_134 = []
        for s_134 in series_134:
            lineas_134.append(
                f"- **{s_134['nombre']}** (*{s_134['ruta']}* - Cuadro 134): **{s_134['ultimo_valor']:,.2f}** (Corte: {s_134['ultimo_periodo']})"
            )

        bloque_132 = "\n".join(lineas_desglose)
        bloque_134 = "\n".join(lineas_134)
        return (
            "### Familia Completa de Índices de Precios de Exportaciones (IPX) — BCEData (Cuadros 132 y 134)\n\n"
            "En la estadística oficial del **Banco Central del Ecuador (BCEData)**, la familia de **Índices de Precios de Exportaciones (IPX)** "
            "no se limita a un solo producto, sino que comprende el índice agregado **TOTAL EXPORTACIONES (Ponderación 100%)** y "
            f"**{len(series_132) - 1} series desagregadas por grupo de productos principales** en el **Cuadro 132 (3.5.1 Exportaciones por Grupo de Productos)**, "
            "además del empalme general con los términos de intercambio en el **Cuadro 134 (3.5.3 Índices IPX - IPM - ITI)**.\n\n"
            f"En el último corte oficial publicado (**{corte_ref}**), el **IPX Total Exportaciones (Ponderación 100)** se sitúa en **{val_total:,.2f} puntos** "
            "(medido en `Indice`, frecuencia `Mensual`). Sus principales componentes por peso en la canasta exportadora son Petróleo crudo (ponderación 27,7%), "
            "Camarón (22,1%), Banano (10,8%), Cacao en grano (10,5%) y Conservas de pescado y mariscos (5,5%).\n\n"
            f"#### 1. Desglose Completo de Series IPX por Grupo de Productos — Cuadro 132 ({len(series_132)} series oficiales)\n"
            f"{bloque_132}\n\n"
            "#### 2. Índices Generales de Comercio Exterior y Términos de Intercambio — Cuadro 134\n"
            f"{bloque_134}"
        )

    # 2. Familia IPM: Índices de Precios de Importaciones (Cuadro 133 y Cuadro 134)
    es_ipm = any(k in p for k in ("ipm", "precio de importac", "precios de importac", "precios importac", "indice de importac", "indices de importac"))
    if es_ipm:
        _correr("buscar_indicador", consulta="Índice de precios de importaciones (IPM)")
        _correr("consultar_serie", indicador="Índice de Precios de Importación: Total (IPM)")
        series_133 = _extraer_series_de_cuadro(
            client_bce, 133, "Mensual", "Indice",
            "Cuadro 133 (3.5.2 Índices de Precios, Valor y Volumen de Importaciones por Uso o Destino Económico)",
            filtro_ruta="Índice de precios de importaciones"
        )
        if not series_133:
            return None
        total_ipm = series_133[0]
        desglose_133 = "\n".join([
            f"- **{s['nombre']}** (*Ruta:* `{s['ruta']}`): **{s['ultimo_valor']:,.2f}** (Corte: {s['ultimo_periodo']} | Rango: {s['desde']} a {s['hasta']})"
            for s in series_133
        ])
        return (
            "### Familia Completa de Índices de Precios de Importaciones (IPM) — BCEData (Cuadro 133)\n\n"
            "De acuerdo con el **Cuadro 133 (3.5.2 Importaciones por Uso o Destino Económico)** de **BCEData**, la familia del "
            "**Índice de Precios de Importaciones (IPM)** está conformada por el índice agregado **TOTAL IMPORTACIONES (Ponderación 100%)** "
            f"y **{len(series_133) - 1} grupos según uso o destino económico** (Combustibles y Lubricantes, Materias Primas, Bienes de Consumo, "
            f"Bienes de Capital y Diversos). Al último corte oficial (**{total_ipm['ultimo_periodo']}**), el índice total registra **{total_ipm['ultimo_valor']:,.2f} puntos**.\n\n"
            f"#### Desglose Completo de Series IPM — Cuadro 133 ({len(series_133)} series oficiales)\n"
            f"{desglose_133}"
        )

    # 3. ITER / Índices de Tipo de Cambio Real (Cuadro 6 - 3.4.1)
    if any(k in p for k in ("iter", "tipo de cambio", "cambio efectivo", "cambio real", "tcr")):
        series_c6 = _extraer_series_de_cuadro(
            client_bce, 6, "Mensual", "Indice", "Cuadro 6 (3.4.1 Ecuador: Índices de Tipo de Cambio Real)"
        )
        if not series_c6:
            return None

        pais_solicitado = next((pais for pais in _PAISES_BILATERALES_ITER if pais in p), None)
        pide_todos = any(w in p for w in ("bilaterales", "todos los indices", "familia", "paises", "desglose", "lista"))

        # Caso 3A: El usuario pidió un país bilateral específico (ej. 'ITER Perú')
        if pais_solicitado:
            match_pais = next((s for s in series_c6 if pais_solicitado in normalize_text(f"{s['nombre']} {s['ruta']}")), None)
            if match_pais:
                _correr("consultar_serie", indicador=match_pais["clave"])
                s_pd = _serie(ctx, match_pais["clave"], "nivel")
                return _formatear_respuesta_serie(
                    s_pd,
                    f"Índice de Tipo de Cambio Real Bilateral: {match_pais['nombre']} (Ruta: {match_pais['ruta']})",
                    match_pais["unidad"],
                    match_pais["cuadro"],
                    p, anio, None, mes
                )

        # Caso 3B: El usuario pidió la familia completa de índices de tipo de cambio real
        efectivo_item = next((s for s in series_c6 if "efectivo real" in normalize_text(f"{s['nombre']} {s['ruta']}")), series_c6[0])
        if pide_todos:
            _correr("buscar_indicador", consulta="Índice de Tipo de Cambio Efectivo Real (ITER)")
            _correr("consultar_serie", indicador="Índice de Tipo de Cambio Efectivo Real (ITER)")
            lineas_c6 = "\n".join([
                f"- **{s['nombre']}** (*Ruta:* `{s['ruta']}`): **{s['ultimo_valor']:,.2f}** (Corte: {s['ultimo_periodo']} | Rango: {s['desde']} a {s['hasta']})"
                for s in series_c6
            ])
            return (
                "### Familia Completa de Índices de Tipo de Cambio Real (ITER Efectivo y Bilaterales) — Cuadro 6\n\n"
                "En **BCEData (Cuadro 6 - 3.4.1 Ecuador: Índices de Tipo de Cambio Real)**, el indicador principal y agregado es el "
                f"**Índice de Tipo de Cambio Efectivo Real (`EFECTIVO REAL`)**, el cual se ubica en **{efectivo_item['ultimo_valor']:,.2f} puntos** "
                f"al corte de **{efectivo_item['ultimo_periodo']}** (frecuencia `Mensual`, unidad `Indice`). Adicionalmente, el cuadro publica "
                f"**{len(series_c6) - 1} índices bilaterales reales** correspondientes a los principales socios comerciales del Ecuador.\n\n"
                f"#### Desglose Completo del Cuadro 6 ({len(series_c6)} series oficiales)\n"
                f"{lineas_c6}"
            )

        # Caso 3C: El usuario pidió 'ITER', 'ITER efectivo' o 'Índice de Tipo de Cambio Efectivo Real' -> Coincidencia exacta con la serie global EFECTIVO REAL
        _correr("consultar_serie", indicador="Índice de Tipo de Cambio Efectivo Real (ITER)")
        s_iter = _serie(ctx, "Índice de Tipo de Cambio Efectivo Real (ITER)", "nivel")
        resp_base = _formatear_respuesta_serie(
            s_iter,
            "Índice de Tipo de Cambio Efectivo Real — EFECTIVO REAL (ITER)",
            "Indice",
            "Cuadro 6 (3.4.1 Ecuador: Índices de Tipo de Cambio Real, Ruta: efectivo real)",
            p, anio, None, mes
        )
        resp_base += (
            "\n\n> ℹ️ **Verificación de metadatos (BCEData):** Esta cifra corresponde estrictamente a la serie agregada global "
            "**`EFECTIVO REAL`** (`token: NzQ5OjAzMDBjZTViNDU3YzlhNzk`) del **Cuadro 6 (3.4.1 Ecuador: Índices de Tipo de Cambio Real)**, "
            "excluyendo las 16 series bilaterales por país individual que también integran dicho cuadro."
        )
        return resp_base

    # 4. Cuadro 92 (4.3.3 Producto interno bruto (PIB): Enfoque del ingreso, cobertura exclusiva 2018-2024)
    if any(k in p for k in ("enfoque del ingreso", "cuadro 92", "4 3 3", "remuneraciones", "excedente bruto", "ingreso mixto", "otros elementos del pib")):
        series_92 = _extraer_series_de_cuadro(
            client_bce, 92, "Anual", "Millones de USD",
            "Cuadro 92 (4.3.3 Producto interno bruto (PIB): Enfoque del ingreso)"
        )
        if series_92:
            _correr("buscar_indicador", consulta="Cuadro 92 Enfoque del Ingreso")
            for s92 in series_92:
                _correr(
                    "consultar_serie",
                    indicador=s92["clave"],
                    desde=(f"{anio}-01-01" if anio else ""),
                    hasta=(f"{anio}-12-31" if anio else "")
                )
            rango_92 = f"{series_92[0]['desde']} a {series_92[0]['hasta']}"
            if anio and (anio < int(str(series_92[0]["desde"])[:4]) or anio > int(str(series_92[0]["hasta"])[:4])):
                lineas_vacias = "\n".join([
                    f"- No existen datos disponibles en BCEData para **{s['nombre']}** (`{s['ruta']}`) en **{anio}**."
                    for s in series_92
                ])
                return (
                    f"### Cuadro 92 (4.3.3 Producto Interno Bruto: Enfoque del Ingreso) — Año {anio}\n\n"
                    f"No existen datos disponibles en BCEData para **Producto Interno Bruto (PIB): Enfoque del Ingreso (Cuadro 92)** en **{anio}**.\n\n"
                    f"{lineas_vacias}\n\n"
                    f"> ℹ️ **Verificación oficial en BCEData:** El **Cuadro 92 (4.3.3 Enfoque del Ingreso)** tiene cobertura oficial publicada únicamente desde **{rango_92}**. "
                    "De acuerdo con las reglas de integridad estadística, no se estiman ni deducen valores para años fuera de ese rango."
                )
            lineas_92 = []
            for s in series_92:
                if anio:
                    s_pd = _serie(ctx, s["clave"], "nivel")
                    s_a = s_pd[s_pd.index.year == anio]
                    if not s_a.empty:
                        lineas_92.append(f"- **{s['nombre']}** (*Ruta:* `{s['ruta']}`): **{s_a.iloc[-1]:,.3f} {s['unidad']}** (Año {anio})")
                    else:
                        lineas_92.append(f"- No existen datos disponibles en BCEData para **{s['nombre']}** en **{anio}**.")
                else:
                    lineas_92.append(
                        f"- **{s['nombre']}** (*Ruta:* `{s['ruta']}`): **{s['ultimo_valor']:,.3f} {s['unidad']}** "
                        f"(Corte: {s['ultimo_periodo']} | Rango disponible: {s['desde']} a {s['hasta']})"
                    )
            desglose_92 = "\n".join(lineas_92)
            titulo_a = f" — Año {anio}" if anio else f" (Cobertura oficial: {rango_92})"
            return (
                f"### Cuadro 92 (4.3.3 Producto Interno Bruto: Enfoque del Ingreso){titulo_a}\n\n"
                "De acuerdo con los registros oficiales de **BCEData (Cuadro 92 - 4.3.3 Enfoque del Ingreso)**, los componentes publicados "
                "(con diferenciación estricta entre **Valor Agregado Bruto VAB** y **Producto Interno Bruto PIB = VAB + Otros elementos del PIB**) son:\n\n"
                f"{desglose_92}"
            )

    return None


def _responder_hitos_gobiernos_bce(p: str, ctx: dict) -> Optional[str]:
    """
    Genera un análisis y resumen narrativo de hitos económicos de gobiernos del Ecuador
    sustentado EXCLUSIVAMENTE en los indicadores macroeconómicos de la API de BCEData.
    """
    terminos_gob = ("gobierno", "gobiernos", "hito", "hitos", "presidenc", "presidente", "correa", "moreno", "lasso", "noboa", "mahuad")
    if not any(t in p for t in terminos_gob):
        return None

    s_inf = _serie(ctx, "Inflación Anual (IPC)", "nivel")
    s_pib = _serie(ctx, "Crecimiento Anual del PIB Real (Cuadro 90)", "nivel")
    s_rin = _serie(ctx, "Reservas Internacionales (RI)", "nivel")
    s_bal = _serie(ctx, "Balanza Comercial Total", "nivel")
    s_embi = _serie(ctx, "Riesgo País (EMBI+)", "nivel")
    s_deu = _serie(ctx, "Deuda Pública Total", "nivel")

    for ind_g in (
        "Inflación Anual (IPC)",
        "Crecimiento Anual del PIB Real (Cuadro 90)",
        "Reservas Internacionales (RI)",
        "Balanza Comercial Total",
        "Riesgo País (EMBI+)"
    ):
        _correr("consultar_serie", indicador=ind_g)

    periodos_gob = [
        ("2000–2006 (Consolidación de la Dolarización)", 2000, 2006, "correa" not in p and "moreno" not in p and "lasso" not in p and "noboa" not in p),
        ("2007–2017 (Gobierno de Rafael Correa)", 2007, 2017, "correa" in p or not any(g in p for g in ("moreno", "lasso", "noboa"))),
        ("2017–2021 (Gobierno de Lenín Moreno)", 2017, 2021, "moreno" in p or not any(g in p for g in ("correa", "lasso", "noboa"))),
        ("2021–2023 (Gobierno de Guillermo Lasso)", 2021, 2023, "lasso" in p or not any(g in p for g in ("correa", "moreno", "noboa"))),
        ("2023–Presente (Gobierno de Daniel Noboa)", 2023, 2026, "noboa" in p or not any(g in p for g in ("correa", "moreno", "lasso"))),
    ]

    parrafos = []
    for titulo_p, y_ini, y_fin, incluir in periodos_gob:
        if not incluir:
            continue
        inf_sub = s_inf[(s_inf.index.year >= y_ini) & (s_inf.index.year <= y_fin)]
        pib_sub = s_pib[(s_pib.index.year >= y_ini) & (s_pib.index.year <= y_fin)]
        rin_sub = s_rin[(s_rin.index.year >= y_ini) & (s_rin.index.year <= y_fin)]
        bal_sub = s_bal[(s_bal.index.year >= y_ini) & (s_bal.index.year <= y_fin)]
        embi_sub = s_embi[(s_embi.index.year >= y_ini) & (s_embi.index.year <= y_fin)]
        deu_sub = s_deu[(s_deu.index.year >= y_ini) & (s_deu.index.year <= y_fin)]

        partes_datos = []
        if not inf_sub.empty:
            partes_datos.append(
                f"una **Inflación Anual (IPC - Cuadro 63)** promedio de **{inf_sub.mean():.2f}%** "
                f"(mínimo de {inf_sub.min():.2f}% y máximo de {inf_sub.max():.2f}%, cerrando el tramo en {inf_sub.iloc[-1]:.2f}%)"
            )
        if not pib_sub.empty:
            partes_datos.append(
                f"un **Crecimiento Anual del PIB Real (Cuadro 90 - Enfoque del Gasto)** con media anual de **{pib_sub.mean():.2f}%** "
                f"(rango anual entre {pib_sub.min():.2f}% y {pib_sub.max():.2f}%)"
            )
        if not rin_sub.empty:
            partes_datos.append(
                f"**Reservas Internacionales (RI - Cuadro 36)** con promedio de **${rin_sub.mean():,.1f} Millones de USD** "
                f"y cierre del período en **${rin_sub.iloc[-1]:,.1f} Millones de USD** ({_fmt_idx(rin_sub.index[-1])})"
            )
        if not bal_sub.empty:
            partes_datos.append(
                f"un saldo acumulado de **Balanza Comercial Total (Cuadro 71)** de **${bal_sub.sum():,.1f} Millones de USD** "
                f"(media mensual de ${bal_sub.mean():,.1f} Millones de USD)"
            )
        if not embi_sub.empty:
            partes_datos.append(
                f"un **Riesgo País (EMBI+ - Cuadro 8)** promedio de **{embi_sub.mean():,.0f} puntos básicos** "
                f"(cierre del tramo en {embi_sub.iloc[-1]:,.0f} puntos)"
            )
        if not deu_sub.empty:
            partes_datos.append(
                f"un registro de **Deuda Pública Externa (Cuadro 4)** al cierre del tramo de **${deu_sub.iloc[-1]:,.1f} Millones de USD**"
            )

        if partes_datos:
            resumen_p = "; ".join(partes_datos)
            parrafos.append(f"#### {titulo_p}\nDurante el período **{y_ini}–{y_fin}**, los registros oficiales de **BCEData** reflejan {resumen_p}.")

    if not parrafos:
        return None

    cuerpo = "\n\n".join(parrafos)
    return (
        "### Desempeño e Hitos Macroeconómicos por Períodos de Gobierno del Ecuador (BCEData)\n\n"
        "A continuación se presenta la síntesis de la evolución macroeconómica del Ecuador por períodos gubernamentales, "
        "sustentada **exclusivamente en las series históricas oficiales publicadas por el Banco Central del Ecuador (BCEData)**:\n\n"
        f"{cuerpo}"
    )


def _fallback_determinista(pregunta: str, ctx: dict, historial: Optional[list] = None) -> str:
    """
    Motor determinista analítico general en Python.
    Calcula cifras exactas con pandas sobre datos reales de BCE Data sin requerir LLM.
    Mantiene memoria del contexto de la conversación (historial), aplica guardrails de dominio,
    resuelve familias completas de series (IPX, IPM, ITER), hitos económicos por gobierno y busca en vivo en BCEData.
    """
    # 0. Guardrail estricto de dominio temático
    if _es_consulta_fuera_de_dominio(pregunta, historial):
        return MENSAJE_FUERA_DE_DOMINIO

    p = normalize_text(pregunta)
    dt_info = _extraer_fecha_consulta(p)
    anio, trimestre, mes = dt_info["anio"], dt_info["trimestre"], dt_info["mes"]

    # 0b. Familias completas de indicadores (IPX en Cuadros 132/134, IPM en Cuadros 133/134) y coincidencia exacta de ITER (Cuadro 6)
    resp_familia = _responder_familia_indicadores(p, ctx, anio, mes)
    if resp_familia:
        return resp_familia

    # 0c. Hitos económicos y desempeño macroeconómico de gobiernos del Ecuador sustentados en BCEData
    resp_gobiernos = _responder_hitos_gobiernos_bce(p, ctx)
    if resp_gobiernos:
        return resp_gobiernos

    # 1. Caso especial: Precios del petróleo combinados (WTI + IPX Petróleo)
    if ("precio" in p or "barril" in p or "cotizacion" in p or "ipx" in p or "indice" in p) and ("petroleo" in p or "crudo" in p or "wti" in p or "oriente" in p):
        s_wti = _serie(ctx, "Petróleo WTI (Mercado Internacional)", "nivel")
        s_ipx = _serie(ctx, "Índice de Precios de Exportación: Petróleo Crudo (IPX)", "nivel")
        _correr("consultar_serie", indicador="Petróleo WTI (Mercado Internacional)")
        _correr("consultar_serie", indicador="Índice de Precios de Exportación: Petróleo Crudo (IPX)")

        resp = "### Precios e Índices del Petróleo Crudo (BCE Data)\n\n"
        if not s_wti.empty:
            if mes and not anio:
                sub_wti = s_wti[s_wti.index.month == mes]
                val_wti = sub_wti.iloc[-1] if not sub_wti.empty else s_wti.iloc[-1]
                fecha_wti = _fmt_idx(sub_wti.index[-1]) if not sub_wti.empty else _fmt_idx(s_wti.index[-1])
            elif anio and mes:
                sub_wti = s_wti[(s_wti.index.year == anio) & (s_wti.index.month == mes)]
                val_wti = sub_wti.iloc[-1] if not sub_wti.empty else s_wti.iloc[-1]
                fecha_wti = _fmt_idx(sub_wti.index[-1]) if not sub_wti.empty else _fmt_idx(s_wti.index[-1])
            else:
                val_wti = s_wti.iloc[-1]
                fecha_wti = _fmt_idx(s_wti.index[-1])
            resp += f"- **Petróleo WTI (Cuadro 99):** **${val_wti:.2f} USD/barril** ({fecha_wti}).\n"

        if not s_ipx.empty:
            if mes and not anio:
                sub_ipx = s_ipx[s_ipx.index.month == mes]
                val_ipx = sub_ipx.iloc[-1] if not sub_ipx.empty else s_ipx.iloc[-1]
                fecha_ipx = _fmt_idx(sub_ipx.index[-1]) if not sub_ipx.empty else _fmt_idx(s_ipx.index[-1])
            elif anio and mes:
                sub_ipx = s_ipx[(s_ipx.index.year == anio) & (s_ipx.index.month == mes)]
                val_ipx = sub_ipx.iloc[-1] if not sub_ipx.empty else s_ipx.iloc[-1]
                fecha_ipx = _fmt_idx(sub_ipx.index[-1]) if not sub_ipx.empty else _fmt_idx(s_ipx.index[-1])
            else:
                val_ipx = s_ipx.iloc[-1]
                fecha_ipx = _fmt_idx(s_ipx.index[-1])
            resp += f"- **Índice IPX Petróleo (Cuadro 132):** **{val_ipx:.2f} puntos** ({fecha_ipx}).\n"
        return resp

    # 2. Consultas conceptuales y de teoría macroeconómica
    es_conceptual = any(w in p for w in [
        "efecto", "relacion", "impacto", "que pasa", "curva", "como afecta",
        "influye", "por que", "causa", "consecuencia", "teoria", "que es",
        "explica", "importancia", "mecanismo", "funciona"
    ])

    if ("inflaci" in p or "ipc" in p or "phillips" in p) and ("desempleo" in p or "empleo" in p or "laboral" in p or "phillips" in p):
        s_inf = _serie(ctx, "Inflación Anual (IPC)", "nivel")
        u_inf = f"{s_inf.iloc[-1]:.2f}% ({_fmt_idx(s_inf.index[-1])})" if not s_inf.empty else "N/D"
        _correr("consultar_serie", indicador="Inflación Anual (IPC)")
        return (
            "### Relación entre Inflación y Desempleo (Teoría Macroeconómica y Caso Ecuador)\n\n"
            "En macroeconomía, la relación entre inflación y desempleo se explica tradicionalmente a través de la **Curva de Phillips**:\n\n"
            "1. **A corto plazo (Relación inversa):** Un aumento en la demanda agregada estimula la producción y el empleo, reduciendo la desocupación. No obstante, al presionar la capacidad productiva y los costos laborales, suele generar incrementos en los precios (mayor inflación).\n"
            "2. **A largo plazo (Curva de Phillips vertical):** No existe un intercambio permanente entre inflación y desempleo. La economía tiende hacia su *tasa natural de desempleo*. Una inflación persistentemente alta deteriora el poder adquisitivo de los salarios, genera incertidumbre y desalienta la inversión productiva, pudiendo terminar elevando el desempleo.\n"
            "3. **Estagflación:** Ocurre cuando un shock negativo de oferta (por ejemplo, subida de materias primas o disrupción energética) eleva la inflación al tiempo que contrae la actividad económica y eleva el desempleo.\n\n"
            "**Contexto específico de Ecuador (Economía Dolarizada):**\n"
            f"- **Inflación oficial actual (BCE Data - IPC Cuadro 63):** Se ubica en **{u_inf}**.\n"
            "- Al estar dolarizado, Ecuador no puede aplicar devaluaciones monetarias competitivas para ajustar el empleo; los ajustes del mercado laboral dependen de la productividad real, competitividad externa, costos de insumos y el marco regulatorio laboral (monitoreado en el Cuadro 68 del BCE)."
        )

    if ("tasa" in p or "interes" in p) and ("inflaci" in p or "precios" in p or "credito" in p or "inversion" in p) and es_conceptual:
        s_tasa = _serie(ctx, "Tasa Activa Referencial", "nivel")
        s_pas = _serie(ctx, "Tasa Pasiva Referencial", "nivel")
        u_tasa = f"{s_tasa.iloc[-1]:.2f}% ({_fmt_idx(s_tasa.index[-1])})" if not s_tasa.empty else "N/D"
        u_pas = f"{s_pas.iloc[-1]:.2f}% ({_fmt_idx(s_pas.index[-1])})" if not s_pas.empty else "N/D"
        _correr("consultar_serie", indicador="Tasa Activa Referencial")
        return (
            "### Efecto de las Tasas de Interés sobre la Inflación, el Crédito y la Inversión\n\n"
            "El canal de transmisión de las tasas de interés es el mecanismo central de equilibrio financiero:\n\n"
            "- **Subida de tasas de interés:** Encarece el crédito para consumo e inversión (FBKF) y premia el ahorro en depósitos a plazo, moderando la demanda agregada y conteniendo presiones inflacionarias.\n"
            "- **Reducción de tasas de interés:** Estimula el acceso al financiamiento productivo e hipotecario, impulsando el PIB y el empleo, aunque con potencial presión sobre precios si la oferta es inelástica.\n\n"
            "**Datos Oficiales en Ecuador (BCE Data - Cuadro 49):**\n"
            f"- **Tasa Activa Referencial:** **{u_tasa}**.\n"
            f"- **Tasa Pasiva Referencial:** **{u_pas}**.\n"
            "- En dolarización, las tasas dependen de la entrada de divisas (exportaciones, remesas, financiamiento externo), el riesgo país (EMBI+) y la liquidez total (M2) del sistema financiero."
        )

    if ("dolariza" in p or "monetaria" in p or "emision" in p) and es_conceptual:
        s_rin = _serie(ctx, "Reservas Internacionales (RI)", "nivel")
        s_m2 = _serie(ctx, "Liquidez Total (M2)", "nivel")
        u_rin = f"${s_rin.iloc[-1]:,.1f} Millones USD ({_fmt_idx(s_rin.index[-1])})" if not s_rin.empty else "N/D"
        u_m2 = f"${s_m2.iloc[-1]:,.1f} Millones USD ({_fmt_idx(s_m2.index[-1])})" if not s_m2.empty else "N/D"
        _correr("consultar_serie", indicador="Reservas Internacionales (RI)")
        _correr("consultar_serie", indicador="Liquidez Total (M2)")
        return (
            "### Funcionamiento de la Dolarización y la Liquidez en Ecuador (BCE Data)\n\n"
            "En una economía oficialmente dolarizada como la ecuatoriana (desde el año 2000), el Banco Central no emite moneda propia. La oferta monetaria es **endógena** y depende de los flujos netos de la balanza de pagos:\n\n"
            "1. **Ancla Nominal de Precios:** Elimina el riesgo de devaluación cambiaria e hiperinflación por emisión inorgánica, manteniendo la inflación convergente con la internacional.\n"
            "2. **Mecanismo de Liquidez:** La masa monetaria crece cuando ingresan divisas por superávit comercial (petróleo, camarón, banano, cacao), remesas o desembolsos externos, y se contrae cuando salen divisas.\n"
            "3. **Indicadores Oficiales Actuales (BCE Data):**\n"
            f"   - **Reservas Internacionales (RI - Cuadro 2):** **{u_rin}**.\n"
            f"   - **Liquidez Total (M2 - Cuadro 3):** **{u_m2}**."
        )

    if ("riesgo pais" in p or "embi" in p) and es_conceptual:
        s_embi = _serie(ctx, "Riesgo País (EMBI+)", "nivel")
        u_embi = f"{s_embi.iloc[-1]:,.0f} puntos básicos ({_fmt_idx(s_embi.index[-1])})" if not s_embi.empty else "N/D"
        _correr("consultar_serie", indicador="Riesgo País (EMBI+)")
        return (
            "### Qué es el Riesgo País (EMBI+) y su Impacto Macroeconómico en Ecuador\n\n"
            "El **EMBI+ (Emerging Markets Bond Index)**, calculado por J.P. Morgan y publicado por el BCE en el Cuadro 18, mide el diferencial (*spread*) de tasa de interés que pagan los bonos soberanos del Ecuador frente a los bonos del Tesoro de EE. UU. (100 puntos = 1% adicional de tasa):\n\n"
            "- **Costo de Financiamiento Externo:** Un EMBI elevado encarece o cierra el acceso del Estado y de la banca privada ecuatoriana a los mercados internacionales de crédito.\n"
            "- **Impacto en Inversión y Tasas Internas:** Al elevar la tasa de descuento exigida por los inversionistas, encarece el fondeo bancario externo, presiona al alza las tasas de interés locales y frena la Formación Bruta de Capital Fijo (FBKF).\n"
            f"- **Último dato oficial en BCE Data (Cuadro 18):** **{u_embi}** (Promedio histórico: {s_embi.mean():,.0f} pts)."
        )

    # 3. Comparación entre múltiples indicadores (ej. Exportaciones vs Importaciones, Petroleras vs No Petroleras)
    multi_inds = _identificar_multiples_indicadores(p)
    if len(multi_inds) >= 2 or "compar" in p or " vs " in p:
        if len(multi_inds) < 2:
            # Buscar todos los indicadores del catálogo que aparezcan mencionados
            for k, v in CATALOGO.items():
                aliases = [normalize_text(a) for a in v.get("aliases", [])]
                if normalize_text(k) in p or any(a in p for a in aliases if len(a) > 3):
                    if k not in multi_inds:
                        multi_inds.append(k)
        if len(multi_inds) >= 2:
            anios_comp = [anio] if anio else [2020, 2021, 2022, 2023, 2024]
            _correr("comparar", indicadores=multi_inds[:3], anios=anios_comp)
            resp = f"### Comparativa Oficial: {' vs. '.join(multi_inds[:3])} (BCE Data)\n\n"
            for ind_k in multi_inds[:3]:
                s_k = _serie(ctx, ind_k, "nivel")
                uni_k = CATALOGO.get(ind_k, {}).get("unidad", "")
                cua_k = f"Cuadro {CATALOGO.get(ind_k, {}).get('grupo', '')}"
                if not s_k.empty:
                    resp += (
                        f"- **{ind_k} ({cua_k}):** Último dato **{s_k.iloc[-1]:,.2f} {uni_k}** "
                        f"({_fmt_idx(s_k.index[-1])}) | Promedio histórico: {s_k.mean():,.2f} {uni_k}.\n"
                    )
            return resp

    # 4. Identificar indicador en catálogo principal (25 series)
    indicador = _identificar_indicador(p, ctx)
    if not indicador and historial:
        # Recuperar indicador del contexto previo solo si es una repregunta corta (ej. '¿y en 2024?', '¿y el promedio?')
        if len(p.split()) <= 6:
            for prev in reversed(historial):
                prev_txt = normalize_text(prev.get("content", ""))
                prev_ind = _identificar_indicador(prev_txt, ctx)
                if prev_ind:
                    indicador = prev_ind
                    break

    if indicador:
        _correr("consultar_serie", indicador=indicador)
        spec = CATALOGO.get(indicador, {})
        unidad = spec.get("unidad", "")
        cuadro = f"Cuadro {spec.get('grupo', '')}"
        s = _serie(ctx, indicador, "nivel")
        return _formatear_respuesta_serie(s, indicador, unidad, cuadro, p, anio, trimestre, mes)

    # 5. Búsqueda en VIVO en los 81 Cuadros / +6,000 series oficiales del portal BCE Data
    stopwords = {
        "los", "las", "del", "por", "con", "sin", "una", "uno", "que", "fue", "son", "mas", "año", "anio", "mes",
        "cual", "como", "cuanto", "donde", "cuando", "quien", "para", "este", "esta", "estos",
        "estas", "tiene", "tienen", "datos", "serie", "series", "valor", "valores", "ecuador",
        "banco", "central", "cuadro", "estadistica", "estadisticas", "promedio", "media",
        "mayor", "menor", "maximo", "minimo", "evolucion", "historico", "anual", "mensual",
        "trimestre", "primer", "segundo", "tercer", "cuarto", "enero", "febrero", "marzo",
        "abril", "mayo", "junio", "julio", "agosto", "septiembre", "octubre", "noviembre",
        "diciembre", "efectos", "efecto", "relacion", "impacto", "sobre", "entre", "desde", "hasta",
        "monto", "nivel", "total", "totales", "fueron", "asciende", "ascienden"
    }
    genericas = {"exportaciones", "exportacion", "importaciones", "importacion", "precio", "precios", "tasa", "tasas", "indice", "indices"}
    palabras_clave = [w for w in re.findall(r'[a-z]{3,}', p) if w not in stopwords]
    especificas = [w for w in palabras_clave if w not in genericas]
    if especificas:
        palabras_clave = especificas
    if palabras_clave:
        query_portal = " ".join(palabras_clave[:3])
        try:
            idx_completo = indice_series()
            hallazgos_idx = buscar_en_indice(query_portal, idx_completo, limit=6)
            if not hallazgos_idx and len(palabras_clave) > 1:
                hallazgos_idx = buscar_en_indice(palabras_clave[0], idx_completo, limit=6)
            if hallazgos_idx:
                mejor = hallazgos_idx[0]
                clave_bce = mejor["clave"]
                nom_s = mejor.get("nombre") or mejor.get("ruta") or query_portal
                uni = mejor.get("unidad", "")
                cuadro_s = f"Cuadro {mejor.get('id_grupo', '')} ({mejor.get('cuadro', '')})".strip()
                _correr("buscar_indicador", consulta=query_portal)
                _correr("consultar_serie", indicador=clave_bce)
                s_portal = _serie(ctx, clave_bce, "nivel")
                if not s_portal.empty:
                    resp_s = _formatear_respuesta_serie(s_portal, nom_s, uni, cuadro_s, p, anio, trimestre, mes)
                    if len(hallazgos_idx) > 1:
                        otras = "\n".join([
                            f"  - **{h.get('nombre') or h.get('ruta')}** (*Ruta:* `{h.get('ruta', '')}` — Cuadro {h.get('id_grupo', '')}: {h.get('cuadro', '')} | {h.get('unidad', '')} | Último: **{h.get('ultimo_valor', 'N/D')}** en {h.get('ultimo_periodo', h.get('hasta', ''))})"
                            for h in hallazgos_idx[1:6]
                        ])
                        resp_s += f"\n\n**Otras series oficiales relacionadas en BCE Data:**\n{otras}"
                    return resp_s

            client_bce = BCEDataClient()
            hallazgos = client_bce.search_series(query_portal, limit=5)
            if not hallazgos and len(palabras_clave) > 1:
                hallazgos = client_bce.search_series(palabras_clave[0], limit=5)
            if hallazgos:
                mejor = hallazgos[0]
                tok = mejor.get("token")
                gid = mejor.get("id_grupo")
                frec = mejor.get("frecuencia", "")
                uni = mejor.get("unidad", "")
                nom_s = mejor.get("nombre_serie") or mejor.get("ruta") or query_portal
                cod_g = mejor.get("cod_grupo") or f"Cuadro {gid}"
                nom_g = mejor.get("nom_grupo") or ""
                cuadro_s = f"{cod_g} {nom_g}".strip()
                if tok and gid:
                    clave_bce = f"bce:{gid}:{frec}:{uni}:{tok}"
                    _correr("buscar_indicador", consulta=query_portal)
                    _correr("consultar_serie", indicador=clave_bce)
                    s_portal = _serie(ctx, clave_bce, "nivel")
                    if not s_portal.empty:
                        resp_s = _formatear_respuesta_serie(s_portal, nom_s, uni, cuadro_s, p, anio, trimestre, mes)
                        if len(hallazgos) > 1:
                            otras = "\n".join([
                                f"  - *{h.get('nombre_serie') or h.get('ruta')}* ({h.get('cod_grupo', '')} - {h.get('unidad', '')})"
                                for h in hallazgos[1:4]
                            ])
                            resp_s += f"\n\n**Otras series oficiales relacionadas en BCE Data:**\n{otras}"
                        return resp_s
        except Exception:
            pass

    # 6. Panorama Macroeconómico Ejecutivo en vivo (para saludos o preguntas generales sobre la economía del Ecuador)
    _correr("listar_indicadores")
    resumen_lineas = []
    indicadores_panorama = [
        "Inflación Anual (IPC)",
        "Crecimiento Anual del PIB Real (Cuadro 90)",
        "Producto Interno Bruto (PIB) Nominal Anual (Precios Corrientes)",
        "Reservas Internacionales (RI)",
        "Liquidez Total (M2)",
        "Tasa Activa Referencial",
        "Balanza Comercial Total",
        "Riesgo País (EMBI+)"
    ]
    for ind_p in indicadores_panorama:
        try:
            s_p = _serie(ctx, ind_p, "nivel")
            if not s_p.empty:
                uni_p = CATALOGO[ind_p]["unidad"]
                cua_p = f"Cuadro {CATALOGO[ind_p]['grupo']}"
                resumen_lineas.append(
                    f"- **{ind_p} ({cua_p}):** **{s_p.iloc[-1]:,.2f} {uni_p}** (Corte: {_fmt_idx(s_p.index[-1])})"
                )
        except Exception:
            pass

    panorama_txt = "\n".join(resumen_lineas)
    return (
        "### Panorama Macroeconómico Oficial del Ecuador (BCE Data en Vivo)\n\n"
        "A continuación se presentan los últimos indicadores oficiales publicados por el Banco Central del Ecuador:\n\n"
        f"{panorama_txt}\n\n"
        "💡 *Puedes consultarme por cualquier indicador específico, año, trimestre, mes, comparación histórica, ranking o concepto macroeconómico.*"
    )


# ----------------------------------------------------------------------------
# Función principal idéntica a la autora: preguntar()
# ----------------------------------------------------------------------------
def preguntar(
    api_key: Optional[str],
    pregunta: str,
    historial: list,
    nombres: list,
    cargar_fn
) -> Tuple[str, list]:
    """
    Función idéntica a la autora:
    Devuelve (respuesta, llamadas_realizadas).
    Soporta transparentemente tanto claves de Google AI Studio (AIza...) como
    claves de Vertex AI Express Mode (AQ....) configuradas en st.secrets o variables de entorno.
    Si no hay clave o fallan los intentos de red/cuota, responde con el motor analítico determinista local.
    """
    _CTX.clear()
    _CTX.update({"cargar": cargar_fn, "nombres": nombres})
    LLAMADAS.clear()

    # Filtro previo de delimitación estricta de dominio (guardrail temático)
    if _es_consulta_fuera_de_dominio(pregunta, historial):
        return MENSAJE_FUERA_DE_DOMINIO, []

    key_str = str(api_key or "").strip()
    if not key_str:
        key_str = os.getenv("GEMINI_API_KEY", "").strip()
    if not key_str:
        try:
            import streamlit as st
            if "GEMINI_API_KEY" in st.secrets:
                key_str = str(st.secrets["GEMINI_API_KEY"]).strip()
        except Exception:
            pass

    # Si no hay clave de API, ejecutar directamente el motor determinista local en Python
    if not key_str:
        resp_local = _fallback_determinista(pregunta, _CTX, historial=historial)
        return resp_local, list(LLAMADAS)

    try:
        from google import genai
        from google.genai import types

        contenidos = [
            types.Content(
                role=("user" if m.get("role") == "user" else "model"),
                parts=[types.Part(text=m.get("content", ""))]
            )
            for m in historial
        ]
        contenidos.append(types.Content(role="user", parts=[types.Part(text=pregunta)]))

        cfg = types.GenerateContentConfig(
            system_instruction=sistema(nombres),
            temperature=0,
            tools=[
                buscar_series,
                operar_serie_unica,
                operar_dos_series,
                operar_multiserie,
                comparar_tramos_temporales,
            ]
        )

        # Detectar automáticamente si es una clave de Vertex AI Express Mode (AQ...) o Google AI Studio (AIza...)
        es_vertex_key = key_str.startswith("AQ.")
        modos_cliente = [True, False] if es_vertex_key else [False, True]

        for usar_vertex in modos_cliente:
            try:
                client = genai.Client(vertexai=usar_vertex, api_key=key_str)
            except Exception:
                continue

            lista_modelos = (
                ["gemini-2.5-flash", "gemini-2.0-flash", "gemini-2.0-flash-lite", "gemini-1.5-flash"]
                if usar_vertex else _modelos(client)
            )

            for modelo in lista_modelos:
                for intento in range(2):
                    LLAMADAS.clear()
                    try:
                        resp = client.models.generate_content(model=modelo, contents=contenidos, config=cfg)
                        texto = resp.text or "No pude generar una respuesta."
                        # Autocorrección automática si el modelo invocó una serie inexistente (status='sin_datos') y se detuvo sin reintentar con IDs válidos
                        hubo_no_encontrada = any(
                            isinstance(c.get("retorno"), dict)
                            and c["retorno"].get("status") == "sin_datos"
                            and "no encontrada" in str(c["retorno"].get("mensaje_error", "")).lower()
                            for c in LLAMADAS
                        )
                        hubo_operacion_ok = any(
                            isinstance(c.get("retorno"), dict)
                            and c["retorno"].get("status") == "ok"
                            and c.get("herramienta") in ("operar_serie_unica", "operar_dos_series", "operar_multiserie", "comparar_tramos_temporales")
                            and c["retorno"].get("operacion") != "buscar_series"
                            for c in LLAMADAS
                        )
                        if hubo_no_encontrada and not hubo_operacion_ok:
                            contenidos_retry = list(contenidos) + [
                                types.Content(role="model", parts=[types.Part(text=texto)]),
                                types.Content(
                                    role="user",
                                    parts=[types.Part(text=(
                                        "AUTOCORRECCIÓN OBLIGATORIA: Usaste un identificador de serie no encontrado. "
                                        "NO te rindas: invoca ahora mismo buscar_series con términos amplios (por ejemplo 'exportaciones totales' e 'IPX' o el indicador solicitado), "
                                        "toma el campo 'id' exacto devuelto por buscar_series y reintenta la operación analítica para entregar el resultado numérico."
                                    ))]
                                )
                            ]
                            resp_retry = client.models.generate_content(model=modelo, contents=contenidos_retry, config=cfg)
                            if resp_retry and resp_retry.text:
                                texto = resp_retry.text
                        proveedor = "Google Vertex AI" if usar_vertex else "Google Gemini AI Studio"
                        LLAMADAS.insert(0, {"herramienta": "motor_ia", "argumentos": {"modelo": modelo, "proveedor": proveedor}})
                        return texto, list(LLAMADAS)
                    except Exception as e:
                        txt = str(e)
                        # Si la API no está habilitada en el proyecto o la clave no corresponde a este modo, romper al siguiente modo
                        if "API_KEY_INVALID" in txt or "API key not valid" in txt or "UNAUTHENTICATED" in txt or "SERVICE_DISABLED" in txt or "PERMISSION_DENIED" in txt:
                            break
                        # Si es cuota agotada (429 / RESOURCE_EXHAUSTED), saltar de inmediato al siguiente modelo Flash
                        if "429" in txt or "RESOURCE_EXHAUSTED" in txt:
                            break
                        # Si es saturación temporal de Google (503 / UNAVAILABLE), esperar brevemente y reintentar
                        if any(c in txt for c in TRANSITORIOS):
                            time.sleep(1.5 * (intento + 1))
                            continue
                        break  # 404 u otro error: saltar al siguiente modelo de la lista

    except Exception:
        pass

    # Si todos los intentos de red fallaron, devolver respuesta determinista local garantizada
    resp_local = _fallback_determinista(pregunta, _CTX, historial=historial)
    return resp_local, list(LLAMADAS)


# Exportaciones convenientes para mantener compatibilidad
class HerramientasBCE:
    def __init__(self, client: Optional[BCEDataClient] = None):
        self.client = client or BCEDataClient()

    def operar_serie_unica(
        self,
        id_serie: str,
        operacion: str = "resumen_estadistico_completo",
        p_inicio: Optional[str] = None,
        p_fin: Optional[str] = None,
        desde: Optional[str] = None,
        hasta: Optional[str] = None,
        ventana: int = 12,
        metodo: Optional[str] = None,
        n: int = 5,
        orden: str = "desc",
    ) -> Dict[str, Any]:
        """Despacha las operaciones de los bloques A, B, D y perfil_estacional_por_mes."""
        return operar_serie_unica(
            id_serie=id_serie,
            operacion=operacion,
            p_inicio=p_inicio or "",
            p_fin=p_fin or "",
            desde=desde or "",
            hasta=hasta or "",
            ventana=ventana,
            metodo=metodo or "",
            n=n,
            orden=orden,
        )

    def operar_dos_series(
        self,
        id_serie_a: str,
        id_serie_b: str,
        operacion: str = "saldo_o_brecha",
        p_inicio: Optional[str] = None,
        p_fin: Optional[str] = None,
        desde: Optional[str] = None,
        hasta: Optional[str] = None,
        periodo_base: Optional[str] = None,
        rezago: int = 0,
    ) -> Dict[str, Any]:
        """Despacha las operaciones del bloque C (excepto HHI/base 100 multiserie)."""
        return operar_dos_series(
            id_serie_a=id_serie_a,
            id_serie_b=id_serie_b,
            operacion=operacion,
            p_inicio=p_inicio or "",
            p_fin=p_fin or "",
            desde=desde or "",
            hasta=hasta or "",
            periodo_base=periodo_base or "",
            rezago=rezago,
        )

    def operar_multiserie(
        self,
        ids_series: List[str],
        operacion: str = "indice_base_100",
        periodo_base: Optional[str] = None,
        periodo: Optional[str] = None,
    ) -> Dict[str, Any]:
        """Despacha indice_base_100 (varias series) e indice_concentracion_hhi."""
        return operar_multiserie(
            ids_series=ids_series,
            operacion=operacion,
            periodo_base=periodo_base or "",
            periodo=periodo or "",
        )

    def comparar_tramos_temporales(
        self,
        id_serie: str,
        rangos_json: Union[str, List[Dict[str, Any]], Dict[str, Any]],
        metodos: Optional[List[str]] = None,
    ) -> Dict[str, Any]:
        """Despacha comparar_subperiodos (ej. gobiernos, décadas o ciclos)."""
        r_str = rangos_json if isinstance(rangos_json, str) else json.dumps(rangos_json, ensure_ascii=False)
        return comparar_tramos_temporales(id_serie=id_serie, rangos_json=r_str, metodos=metodos)

    def listar_series_catalogo(self) -> List[Dict[str, Any]]:
        salida = []
        for k, v in CATALOGO.items():
            salida.append({
                "id": k,
                "nombre": k,
                "unidad": v.get("unidad", ""),
                "cuadro": f"Cuadro {v.get('grupo')}",
                "bcedata": v
            })
        return salida

    def _resolver_serie(self, id_o_clave: str) -> Dict[str, Any]:
        """Obtiene metadatos y etiqueta legible para cualquier serie (del catálogo o dinámica bce:...)."""
        if id_o_clave in CATALOGO:
            meta = CATALOGO[id_o_clave]
            return {
                "id": id_o_clave,
                "nombre": id_o_clave,
                "unidad": meta.get("unidad", ""),
                "unidad_display": meta.get("unidad", ""),
                "cuadro": f"Cuadro {meta.get('grupo', '')}"
            }
        try:
            _, info = cargar(id_o_clave)
            return {
                "id": id_o_clave,
                "nombre": info.get("indicador", id_o_clave),
                "unidad": info.get("unidad", ""),
                "unidad_display": info.get("unidad", ""),
                "cuadro": info.get("cuadro", "")
            }
        except Exception:
            return {"id": id_o_clave, "nombre": id_o_clave, "unidad": "", "unidad_display": "", "cuadro": ""}

    def buscar_series(self, query: str, limit: int = 25, incluir_portal: bool = True) -> List[Dict[str, Any]]:
        q = normalize_text(query)
        resultados = []
        vistos = set()

        # 1. Búsqueda en el catálogo curado local (priorizando coincidencias exactas de siglas y nombres)
        exactos_cat = []
        parciales_cat = []
        pide_pib_q = any(w in q for w in ("pib", "producto interno bruto", "crecimiento"))
        pide_trim_q = any(w in q for w in ("trimestral", "trimestre"))
        pide_vab_q = any(w in q for w in ("vab", "valor agregado"))
        for k, v in CATALOGO.items():
            k_norm = normalize_text(k)
            aliases_norm = [normalize_text(a) for a in v.get("aliases", [])]
            txt = f"{k_norm} {' '.join(aliases_norm)}"
            grupo_v = v.get("grupo")
            if pide_pib_q and not pide_vab_q and grupo_v == 91:
                continue
            item_cat = {
                "id": k,
                "nombre": k,
                "ruta": v.get("ruta", ""),
                "unidad": v.get("unidad", ""),
                "cuadro": f"Cuadro {grupo_v}",
                "clave": k,
                "frecuencia": v.get("frecuencia", ""),
                "origen": "Catálogo Destacado"
            }
            if q and (q == k_norm or q in aliases_norm):
                exactos_cat.append(item_cat)
                vistos.add(k)
            elif q and (q in txt or any(w in txt for w in q.split() if len(w) >= 3)):
                if pide_pib_q and not pide_trim_q and grupo_v == 95:
                    continue
                parciales_cat.append(item_cat)
                vistos.add(k)

        resultados.extend(exactos_cat + parciales_cat)

        # 2. Familias completas y cuadros especializados (IPX en Cuadro 132/134, IPM en 133/134, ITER en Cuadro 6)
        if incluir_portal:
            for item_fam in _buscar_series_familia_bce(query, limit=limit):
                cid = item_fam["clave"]
                if cid not in vistos:
                    resultados.append(item_fam)
                    vistos.add(cid)

        # 3. Índice completo local de TODAS las series de los 81 cuadros de BCEData (insensible a tildes y con sinónimos)
        if incluir_portal and len(resultados) < limit:
            try:
                for e in buscar_en_indice(query, indice_series(), limit=limit):
                    clave = e["clave"]
                    if clave not in vistos:
                        resultados.append({
                            "id": clave,
                            "nombre": e["nombre"],
                            "ruta": e["ruta"],
                            "unidad": e["unidad"],
                            "cuadro": f"Cuadro {e['id_grupo']} ({e['cuadro']})",
                            "clave": clave,
                            "frecuencia": e["frecuencia"],
                            "origen": "BCE Data (Oficial)"
                        })
                        vistos.add(clave)
            except Exception:
                pass

        # 4. Respaldo en el buscador del servidor de BCE Data
        if incluir_portal and len(resultados) < limit:
            try:
                portal_items = self.client.search_series(query, limit=limit)
                for it in portal_items:
                    tok = it.get("token")
                    gid = it.get("id_grupo")
                    frec = it.get("frecuencia", "")
                    uni = it.get("unidad", "")
                    if not tok or not gid:
                        continue
                    clave = f"bce:{gid}:{frec}:{uni}:{tok}"
                    if clave not in vistos:
                        nom = it.get("nombre_serie") or it.get("ruta") or clave
                        cod_g = it.get("cod_grupo") or f"Cuadro {gid}"
                        nom_g = it.get("nom_grupo") or ""
                        cuadro_str = f"{cod_g} {nom_g}".strip()
                        resultados.append({
                            "id": clave,
                            "nombre": nom,
                            "ruta": it.get("ruta") or nom,
                            "unidad": uni,
                            "cuadro": cuadro_str,
                            "clave": clave,
                            "frecuencia": frec,
                            "origen": "BCE Data (Oficial)"
                        })
                        vistos.add(clave)
            except Exception:
                pass

        return resultados[:limit]

    def obtener_serie(self, id_o_clave: str, desde: Optional[str] = None, transformacion: str = "ninguna") -> Dict[str, Any]:
        t_map = {"ninguna": "nivel", "variacion_periodo": "var_periodo", "variacion_interanual": "var_interanual", "diferencia_interanual": "dif_interanual"}
        trans_key = t_map.get(transformacion, transformacion)
        df, info = cargar(id_o_clave)
        s = transformar(df["valor"], trans_key)
        if desde:
            s = s[s.index >= pd.Timestamp(desde)]
        datos = [{"periodo_col": _fmt_idx(i), "valor": round(float(v), 4)} for i, v in s.items()]
        return {
            "id": id_o_clave, "nombre": info.get("indicador", id_o_clave),
            "unidad": info.get("unidad", ""), "cuadro": info.get("cuadro", ""),
            "datos": datos
        }

    def resumen(self, id_o_clave: str, desde: Optional[str] = None) -> Dict[str, Any]:
        s = _serie({"cargar": cargar, "nombres": NOMBRES}, id_o_clave, "nivel", desde=desde)
        if s.empty:
            return {"ultimo_valor": 0, "ultimo_periodo": "N/D", "promedio": 0, "minimo": 0, "maximo": 0}
        return {
            "ultimo_valor": round(float(s.iloc[-1]), 2),
            "ultimo_periodo": _fmt_idx(s.index[-1]),
            "promedio": round(float(s.mean()), 2),
            "minimo": round(float(s.min()), 2),
            "maximo": round(float(s.max()), 2),
            "cambio_absoluto": round(float(s.iloc[-1] - s.iloc[0]), 2),
            "cambio_porcentual": round(float(s.iloc[-1] / s.iloc[0] - 1) * 100, 2) if s.iloc[0] != 0 else 0
        }


DEFAULT_GEMINI_MODEL = "gemini-2.5-flash"


def parse_period_to_ym(p: str) -> Optional[str]:
    """Convierte texto de período a formato YYYY-MM o YYYY."""
    if not p:
        return None
    p_str = str(p).strip()
    m_y = re.search(r'\b(20\d\d)\b', p_str)
    year = m_y.group(1) if m_y else None
    meses = {
        "ene": "01", "feb": "02", "mar": "03", "abr": "04", "may": "05", "jun": "06",
        "jul": "07", "ago": "08", "sep": "09", "oct": "10", "nov": "11", "dic": "12"
    }
    p_norm = normalize_text(p_str)
    month = None
    for k, v in meses.items():
        if k in p_norm:
            month = v
            break
    if year and month:
        return f"{year}-{month}"
    if year:
        return year
    return p_str


def crear_excel_series(series_cargadas: Dict[str, Any], metadata_export: Optional[List[Dict[str, Any]]] = None) -> bytes:
    """Genera bytes de Excel (.xlsx) o CSV compatible sin levantar error si falta openpyxl."""
    data_bytes, _, _, _ = exportar_datos_series(series_cargadas, metadata_export)
    return data_bytes


class AgenteBCE:
    """Clase wrapper de compatibilidad que conecta de forma transparente con preguntar()."""
    def __init__(self, herramientas: Optional[HerramientasBCE] = None, api_key: Optional[str] = None):
        self.herramientas = herramientas or HerramientasBCE()
        self.api_key = api_key or os.getenv("GEMINI_API_KEY", "")

    def responder(
        self,
        prompt: str,
        api_key_llm: Optional[str] = None,
        historial: Optional[List[Dict[str, str]]] = None
    ) -> Dict[str, Any]:
        key = api_key_llm or self.api_key
        if not key:
            try:
                import streamlit as st
                if "GEMINI_API_KEY" in st.secrets:
                    key = st.secrets["GEMINI_API_KEY"]
            except Exception:
                pass

        hist = historial or []

        resp, llamadas = preguntar(
            api_key=key,
            pregunta=prompt,
            historial=hist,
            nombres=NOMBRES,
            cargar_fn=cargar
        )

        series_consultadas = []
        for call in llamadas:
            args = call.get("argumentos", {})
            for k in ["id_serie", "id_serie_a", "id_serie_b", "nombre", "indicador", "serie"]:
                if k in args and args[k]:
                    series_consultadas.append(args[k])
            for k_list in ["ids_series", "series", "indicadores"]:
                if k_list in args and isinstance(args[k_list], list):
                    series_consultadas.extend(args[k_list])
            ret = call.get("retorno", {})
            if isinstance(ret, dict):
                sc = ret.get("series_consultadas")
                if isinstance(sc, dict) and sc.get("clave"):
                    series_consultadas.append(sc["clave"])
                elif isinstance(sc, list):
                    for item_sc in sc[:2]:
                        if isinstance(item_sc, dict) and (item_sc.get("clave") or item_sc.get("indicador")):
                            series_consultadas.append(item_sc.get("clave") or item_sc.get("indicador"))

        return {
            "respuesta": resp,
            "trazabilidad": llamadas,
            "series_consultadas": list(dict.fromkeys(series_consultadas))
        }
