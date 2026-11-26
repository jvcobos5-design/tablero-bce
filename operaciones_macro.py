"""
operaciones_macro.py - Módulo determinista con 31 operaciones analíticas macroeconómicas sobre BCEData.

Cumple estrictamente:
1. Contrato de retorno compacto y auditable en las 31 funciones:
   {
       "status": "ok" | "sin_datos" | "periodo_faltante" | "error_metodologico",
       "operacion": str,
       "series_consultadas": dict | list[dict],  # nombre, cuadro, unidad, frecuencia
       "valores_usados": dict,                   # período: valor (solo los estrictamente necesarios)
       "resultado": dict | Any,                  # 2 decimales montos/porcentajes, 4 ratios/índices
       "mensaje_error": str | None
   }
2. Reglas metodológicas bloqueadas en Python:
   - Si falta un período solicitado: status="periodo_faltante" sin interpolar ni inventar datos.
   - Bloquea crecimiento anual calculado como promedio de tasas trimestrales/mensuales (status="error_metodologico").
   - Protección total contra None, NaN, series vacías y división por cero.
"""

import json
import re
from typing import Any, Dict, List, Optional, Tuple, Union

import numpy as np
import pandas as pd

from datos import (
    CATALOGO,
    NOMBRES,
    buscar_en_indice,
    cargar,
    indice_series,
    normalize_text,
    parse_periodo_to_timestamp,
)

MESES_NOMBRES = {
    1: "Enero", 2: "Febrero", 3: "Marzo", 4: "Abril",
    5: "Mayo", 6: "Junio", 7: "Julio", 8: "Agosto",
    9: "Septiembre", 10: "Octubre", 11: "Noviembre", 12: "Diciembre"
}


# =====================================================================
# UTILIDADES INTERNAS DE FORMATO, RESOLUCIÓN Y VALIDACIÓN METODOLÓGICA
# =====================================================================
def _r2(val: Any) -> Optional[float]:
    if val is None or pd.isna(val) or np.isinf(val):
        return None
    return round(float(val), 2)


def _r4(val: Any) -> Optional[float]:
    if val is None or pd.isna(val) or np.isinf(val):
        return None
    return round(float(val), 4)


def _redondear_segun_unidad(val: Any, unidad: str = "") -> Optional[float]:
    if val is None or pd.isna(val) or np.isinf(val):
        return None
    u = (unidad or "").lower()
    if "indice" in u or "índice" in u or "ratio" in u:
        return _r4(val)
    return _r2(val)


def _fmt_ts(ts: Any) -> str:
    if hasattr(ts, "date"):
        return str(ts.date())
    return str(ts)


def _respuesta(
    status: str,
    operacion: str,
    series_consultadas: Union[Dict[str, Any], List[Dict[str, Any]]],
    valores_usados: Dict[str, Any],
    resultado: Any = None,
    mensaje_error: Optional[str] = None,
) -> Dict[str, Any]:
    return {
        "status": status,
        "operacion": operacion,
        "series_consultadas": series_consultadas,
        "valores_usados": valores_usados,
        "resultado": resultado,
        "mensaje_error": mensaje_error if status != "ok" else None,
    }


def _meta_compacta(info: Dict[str, Any]) -> Dict[str, Any]:
    return {
        "nombre": info.get("nombre_serie") or info.get("indicador") or "",
        "cuadro": info.get("cuadro") or "",
        "unidad": info.get("unidad") or "",
        "frecuencia": info.get("frecuencia") or "",
        "ruta": info.get("ruta") or "",
        "clave": info.get("clave") or "",
        "id_grupo": info.get("id_grupo"),
    }


def _cargar_serie_limpia(id_serie: Any) -> Tuple[pd.Series, Dict[str, Any], Optional[str]]:
    """Carga una serie desde BCEData por nombre, alias, clave 'bce:...' o búsqueda en el índice de 81 cuadros."""
    if isinstance(id_serie, tuple) and len(id_serie) == 2 and isinstance(id_serie[0], pd.Series):
        s_in, info_in = id_serie
        s_clean = pd.to_numeric(s_in, errors="coerce").dropna().sort_index()
        return s_clean, _meta_compacta(info_in), None

    nombre_str = str(id_serie or "").strip()
    if not nombre_str:
        return pd.Series(dtype=float), _meta_compacta({"indicador": ""}), "No se especificó un identificador de serie. Invoca buscar_series primero."

    if re.match(r"^\d+$", nombre_str):
        return (
            pd.Series(dtype=float),
            _meta_compacta({"indicador": nombre_str}),
            f"Serie '{nombre_str}' no encontrada en BCEData: los códigos numéricos sueltos no son identificadores válidos. "
            "OBLIGATORIO: invoca buscar_series(consulta='...') con palabras clave (ej. 'exportaciones totales', 'IPX', 'inflacion', 'PIB') "
            "para obtener el campo 'id' exacto y reintenta la operación."
        )

    try:
        df, info = cargar(nombre_str)
    except Exception as e_first:
        try:
            idx = indice_series()
            hallazgos = buscar_en_indice(nombre_str, idx, limit=3)
            if hallazgos:
                df, info = cargar(hallazgos[0]["clave"])
            else:
                return (
                    pd.Series(dtype=float),
                    _meta_compacta({"indicador": nombre_str}),
                    f"Serie '{nombre_str}' no encontrada en BCEData ({e_first}). "
                    "OBLIGATORIO: invoca buscar_series(consulta='...') con términos más amplios o alternativos, toma el campo 'id' válido y reintenta."
                )
        except Exception as e_sec:
            return (
                pd.Series(dtype=float),
                _meta_compacta({"indicador": nombre_str}),
                f"Serie '{nombre_str}' no encontrada en BCEData ({e_sec}). Invoca buscar_series con términos alternativos y reintenta."
            )

    meta = _meta_compacta(info)
    if df is None or df.empty or "valor" not in df.columns:
        return pd.Series(dtype=float), meta, f"No existen datos disponibles en BCEData para {meta['nombre']} ({meta['cuadro']})."

    s = pd.to_numeric(df["valor"], errors="coerce").dropna().sort_index()
    s = s[~np.isinf(s)]
    if s.empty:
        return pd.Series(dtype=float), meta, f"No existen datos numéricos válidos en BCEData para {meta['nombre']} ({meta['cuadro']})."

    return s, meta, None


def _inferir_frecuencia_anual_lag(s: pd.Series, meta: Dict[str, Any]) -> int:
    """Devuelve cuántos períodos conforman 1 año (1=Anual, 4=Trimestral, 12=Mensual)."""
    frec = normalize_text(meta.get("frecuencia", ""))
    if "anual" in frec:
        return 1
    if "trimestral" in frec:
        return 4
    if "mensual" in frec:
        return 12
    if len(s) >= 2:
        try:
            med = float(s.index.to_series().diff().dropna().dt.days.median())
            if med >= 250:
                return 1
            if med >= 60:
                return 4
        except Exception:
            pass
    return 12


def _es_tasa_variacion_pib_subanual(meta: Dict[str, Any]) -> bool:
    """Detecta si la serie es una tasa de variación trimestral o mensual de PIB/VAB (ej. Cuadro 95)."""
    gid = meta.get("id_grupo")
    frec = normalize_text(meta.get("frecuencia", ""))
    uni = normalize_text(meta.get("unidad", ""))
    nom = normalize_text(f"{meta.get('nombre', '')} {meta.get('ruta', '')} {meta.get('clave', '')}")
    if gid == 95 and ("porcentaje" in uni or "variacion" in uni):
        return True
    if frec in ("trimestral", "mensual") and ("porcentaje" in uni or "variacion" in uni):
        if any(w in nom for w in ("pib", "producto interno bruto", "vab", "valor agregado")):
            return True
    return False


def _parse_extremo_fecha(f_str: Optional[str], es_fin: bool = False) -> Optional[pd.Timestamp]:
    if not f_str:
        return None
    s = str(f_str).strip()
    if re.match(r"^\d{4}$", s):
        y = int(s)
        return pd.Timestamp(year=y, month=12, day=31) if es_fin else pd.Timestamp(year=y, month=1, day=1)
    if re.match(r"^\d{4}-\d{2}$", s):
        y, m = int(s[:4]), int(s[5:7])
        if es_fin:
            return pd.Timestamp(year=y, month=m, day=1) + pd.offsets.MonthEnd(1)
        return pd.Timestamp(year=y, month=m, day=1)
    ts = parse_periodo_to_timestamp(s)
    if ts is not None and not pd.isna(ts):
        if es_fin and re.match(r"^(I{1,3}|IV|[TQq]?[1-4])", s, re.IGNORECASE) or re.search(r"(I{1,3}|IV|[TQq][1-4])$", s, re.IGNORECASE):
            return ts + pd.offsets.MonthEnd(1)
        return ts
    return None


def _filtrar_rango(
    s: pd.Series,
    meta: Dict[str, Any],
    desde: Optional[str] = None,
    hasta: Optional[str] = None
) -> Tuple[pd.Series, Optional[str]]:
    """Filtra la serie por [desde, hasta] sin inventar ni extrapolar períodos fuera de cobertura."""
    if s.empty:
        return s, f"No existen datos disponibles en BCEData para {meta['nombre']} ({meta['cuadro']})."

    rango_disp = f"{_fmt_ts(s.index[0])} a {_fmt_ts(s.index[-1])}"
    ts_d = _parse_extremo_fecha(desde, es_fin=False) if desde else None
    ts_h = _parse_extremo_fecha(hasta, es_fin=True) if hasta else None

    if desde and ts_d is None:
        return pd.Series(dtype=float), f"Formato de fecha 'desde' inválido: '{desde}'."
    if hasta and ts_h is None:
        return pd.Series(dtype=float), f"Formato de fecha 'hasta' inválido: '{hasta}'."

    # Si piden un año específico o un rango completamente fuera del rango oficial de la serie (ej. 2008 en Cuadro 92 que inicia en 2018)
    if ts_d is not None and ts_h is not None:
        if ts_h < s.index[0] or ts_d > s.index[-1]:
            per_txt = desde if desde == hasta or (str(desde)[:4] == str(hasta)[:4] and len(str(desde)) >= 4) else f"{desde} a {hasta}"
            return (
                pd.Series(dtype=float),
                f"No existen datos disponibles en BCEData para {meta['nombre']} ({meta['cuadro']}) en {per_txt}. Rango oficial disponible: {rango_disp}."
            )

    sub = s
    if ts_d is not None:
        sub = sub[sub.index >= ts_d]
    if ts_h is not None:
        sub = sub[sub.index <= ts_h]

    if sub.empty:
        per_txt = f"{desde or ''} a {hasta or ''}".strip(" a")
        return (
            pd.Series(dtype=float),
            f"No existen datos disponibles en BCEData para {meta['nombre']} ({meta['cuadro']}) en {per_txt}. Rango oficial disponible: {rango_disp}."
        )
    return sub, None


def _ubicar_periodo(
    s: pd.Series,
    p_str: Optional[str],
    meta: Dict[str, Any],
    por_defecto: str = "ultimo"
) -> Tuple[Optional[pd.Timestamp], Optional[float], Optional[str]]:
    """
    Ubica un período específico en la serie SIN interpolar ni aproximar con años cercanos.
    Si p_str no existe en la serie, devuelve error para activar status='periodo_faltante'.
    """
    if s.empty:
        return None, None, f"No existen datos disponibles en BCEData para {meta['nombre']} ({meta['cuadro']})."

    if p_str is None or str(p_str).strip() == "":
        if por_defecto == "primero":
            return s.index[0], float(s.iloc[0]), None
        if por_defecto == "penultimo":
            if len(s) < 2:
                return None, None, f"La serie {meta['nombre']} no cuenta con período anterior suficiente."
            return s.index[-2], float(s.iloc[-2]), None
        return s.index[-1], float(s.iloc[-1]), None

    raw = str(p_str).strip()
    rango_disp = f"{_fmt_ts(s.index[0])} a {_fmt_ts(s.index[-1])}"

    # 1. Coincidencia exacta YYYY-MM-DD
    for idx_ts, val in s.items():
        if _fmt_ts(idx_ts) == raw:
            return idx_ts, float(val), None

    # 2. Año exacto 'YYYY'
    if re.match(r"^\d{4}$", raw):
        y = int(raw)
        sub = s[s.index.year == y]
        if sub.empty:
            return (
                None,
                None,
                f"No existen datos disponibles en BCEData para {meta['nombre']} ({meta['cuadro']}) en {raw}. Rango oficial disponible: {rango_disp}."
            )
        return sub.index[-1], float(sub.iloc[-1]), None

    # 3. Año-Mes 'YYYY-MM'
    m_ym = re.match(r"^(\d{4})[\-\./](\d{1,2})$", raw)
    if m_ym:
        y, m = int(m_ym.group(1)), int(m_ym.group(2))
        sub = s[(s.index.year == y) & (s.index.month == m)]
        if sub.empty:
            return (
                None,
                None,
                f"No existen datos disponibles en BCEData para {meta['nombre']} ({meta['cuadro']}) en {raw}. Rango oficial disponible: {rango_disp}."
            )
        return sub.index[-1], float(sub.iloc[-1]), None

    # 4. Trimestre ('2024-I', '2024-T1', 'I 2024', etc.)
    m_q1 = re.match(r"^(\d{4})[\s\-\./]*(I{1,3}|IV|[TQq]?[1-4])$", raw, re.IGNORECASE)
    m_q2 = re.match(r"^(I{1,3}|IV|[TQq]?[1-4])[\s\-\./]+(\d{4})$", raw, re.IGNORECASE)
    if m_q1 or m_q2:
        y = int(m_q1.group(1)) if m_q1 else int(m_q2.group(2))
        q_tok = (m_q1.group(2) if m_q1 else m_q2.group(1)).upper().lstrip("TQ")
        q_months = {"I": (1, 2, 3), "1": (1, 2, 3), "II": (4, 5, 6), "2": (4, 5, 6), "III": (7, 8, 9), "3": (7, 8, 9), "IV": (10, 11, 12), "4": (10, 11, 12)}
        meses_q = q_months.get(q_tok, ())
        sub = s[(s.index.year == y) & (s.index.month.isin(meses_q))]
        if sub.empty:
            return (
                None,
                None,
                f"No existen datos disponibles en BCEData para {meta['nombre']} ({meta['cuadro']}) en {raw}. Rango oficial disponible: {rango_disp}."
            )
        return sub.index[-1], float(sub.iloc[-1]), None

    # 5. Parseo con parse_periodo_to_timestamp (ej. 'Sep 2024', 'Ene-2024')
    ts = parse_periodo_to_timestamp(raw)
    if ts is not None and not pd.isna(ts):
        if ts in s.index:
            return ts, float(s.loc[ts]), None
        sub = s[(s.index.year == ts.year) & (s.index.month == ts.month)]
        if not sub.empty:
            return sub.index[-1], float(sub.iloc[-1]), None

    return (
        None,
        None,
        f"No existen datos disponibles en BCEData para {meta['nombre']} ({meta['cuadro']}) en {raw}. Rango oficial disponible: {rango_disp}."
    )


def _dict_valores_compacto(s: pd.Series, unidad: str = "", max_items: int = 12) -> Dict[str, float]:
    """Convierte una serie en un diccionario compacto {periodo: valor} sin exceder max_items."""
    sub = s.tail(max_items) if len(s) > max_items else s
    return {_fmt_ts(i): _redondear_segun_unidad(v, unidad) for i, v in sub.items()}


# =====================================================================
# BLOQUE A: DIFERENCIAS Y CRECIMIENTO (10 FUNCIONES)
# =====================================================================
def diferencia_entre_periodos(
    id_serie: Any,
    p_inicio: Optional[str] = None,
    p_fin: Optional[str] = None
) -> Dict[str, Any]:
    """1. Diferencia absoluta entre dos períodos específicos: valor(p_fin) - valor(p_inicio)."""
    op = "diferencia_entre_periodos"
    s, meta, err = _cargar_serie_limpia(id_serie)
    if err:
        return _respuesta("sin_datos", op, meta, {}, None, err)

    ts_fin, v_fin, err_fin = _ubicar_periodo(s, p_fin, meta, por_defecto="ultimo")
    if err_fin:
        return _respuesta("periodo_faltante", op, meta, {}, None, err_fin)

    ts_ini, v_ini, err_ini = _ubicar_periodo(s, p_inicio, meta, por_defecto="primero")
    if err_ini:
        return _respuesta("periodo_faltante", op, meta, {}, None, err_ini)

    k_ini, k_fin = _fmt_ts(ts_ini), _fmt_ts(ts_fin)
    u = meta["unidad"]
    valores = {k_ini: _redondear_segun_unidad(v_ini, u), k_fin: _redondear_segun_unidad(v_fin, u)}
    res = {
        "periodo_inicio": k_ini,
        "valor_inicio": _redondear_segun_unidad(v_ini, u),
        "periodo_fin": k_fin,
        "valor_fin": _redondear_segun_unidad(v_fin, u),
        "diferencia_absoluta": _r2(v_fin - v_ini),
        "unidad": u,
    }
    return _respuesta("ok", op, meta, valores, res)


def diferencia_periodo_anterior(
    id_serie: Any,
    p_fin: Optional[str] = None,
    desde: Optional[str] = None,
    hasta: Optional[str] = None
) -> Dict[str, Any]:
    """2. Diferencia absoluta respecto al período inmediato anterior: valor(t) - valor(t-1)."""
    op = "diferencia_periodo_anterior"
    s, meta, err = _cargar_serie_limpia(id_serie)
    if err:
        return _respuesta("sin_datos", op, meta, {}, None, err)

    if desde or hasta:
        s, err_r = _filtrar_rango(s, meta, desde, hasta)
        if err_r:
            return _respuesta("periodo_faltante", op, meta, {}, None, err_r)

    if len(s) < 2:
        return _respuesta("error_metodologico", op, meta, _dict_valores_compacto(s, meta["unidad"]), None, "Se requieren al menos 2 observaciones para calcular la diferencia respecto al período anterior.")

    ts_fin, v_fin, err_fin = _ubicar_periodo(s, p_fin, meta, por_defecto="ultimo")
    if err_fin:
        return _respuesta("periodo_faltante", op, meta, {}, None, err_fin)

    pos = s.index.get_loc(ts_fin)
    if isinstance(pos, slice) or isinstance(pos, np.ndarray):
        pos = int(np.where(s.index == ts_fin)[0][-1])
    if pos == 0:
        return _respuesta("periodo_faltante", op, meta, {_fmt_ts(ts_fin): _r2(v_fin)}, None, f"No existe un período anterior a {_fmt_ts(ts_fin)} en BCEData para {meta['nombre']}.")

    ts_ant = s.index[pos - 1]
    v_ant = float(s.iloc[pos - 1])
    k_ant, k_fin = _fmt_ts(ts_ant), _fmt_ts(ts_fin)
    u = meta["unidad"]
    valores = {k_ant: _redondear_segun_unidad(v_ant, u), k_fin: _redondear_segun_unidad(v_fin, u)}
    res = {
        "periodo_anterior": k_ant,
        "valor_anterior": _redondear_segun_unidad(v_ant, u),
        "periodo_actual": k_fin,
        "valor_actual": _redondear_segun_unidad(v_fin, u),
        "diferencia_periodo_anterior": _r2(v_fin - v_ant),
        "unidad": u,
    }
    return _respuesta("ok", op, meta, valores, res)


def diferencia_interanual(
    id_serie: Any,
    p_fin: Optional[str] = None,
    desde: Optional[str] = None,
    hasta: Optional[str] = None
) -> Dict[str, Any]:
    """3. Diferencia absoluta interanual: valor(t) - valor(t - lag_anual)."""
    op = "diferencia_interanual"
    s, meta, err = _cargar_serie_limpia(id_serie)
    if err:
        return _respuesta("sin_datos", op, meta, {}, None, err)

    lag = _inferir_frecuencia_anual_lag(s, meta)
    ts_fin, v_fin, err_fin = _ubicar_periodo(s, p_fin or hasta, meta, por_defecto="ultimo")
    if err_fin:
        return _respuesta("periodo_faltante", op, meta, {}, None, err_fin)

    pos = int(np.where(s.index == ts_fin)[0][-1])
    if pos < lag:
        return _respuesta("periodo_faltante", op, meta, {_fmt_ts(ts_fin): _r2(v_fin)}, None, f"No existe observación interanual previa (rezago={lag}) para {_fmt_ts(ts_fin)} en {meta['nombre']}.")

    ts_base = s.index[pos - lag]
    v_base = float(s.iloc[pos - lag])
    k_base, k_fin = _fmt_ts(ts_base), _fmt_ts(ts_fin)
    u = meta["unidad"]
    valores = {k_base: _redondear_segun_unidad(v_base, u), k_fin: _redondear_segun_unidad(v_fin, u)}
    res = {
        "periodo_base_interanual": k_base,
        "valor_base": _redondear_segun_unidad(v_base, u),
        "periodo_actual": k_fin,
        "valor_actual": _redondear_segun_unidad(v_fin, u),
        "diferencia_interanual": _r2(v_fin - v_base),
        "rezago_periodos": lag,
        "unidad": u,
    }
    return _respuesta("ok", op, meta, valores, res)


def variacion_porcentual_entre_periodos(
    id_serie: Any,
    p_inicio: Optional[str] = None,
    p_fin: Optional[str] = None
) -> Dict[str, Any]:
    """4. Variación porcentual entre dos períodos: ((valor(p_fin) - valor(p_inicio)) / |valor(p_inicio)|) * 100."""
    op = "variacion_porcentual_entre_periodos"
    s, meta, err = _cargar_serie_limpia(id_serie)
    if err:
        return _respuesta("sin_datos", op, meta, {}, None, err)

    ts_fin, v_fin, err_fin = _ubicar_periodo(s, p_fin, meta, por_defecto="ultimo")
    if err_fin:
        return _respuesta("periodo_faltante", op, meta, {}, None, err_fin)

    ts_ini, v_ini, err_ini = _ubicar_periodo(s, p_inicio, meta, por_defecto="primero")
    if err_ini:
        return _respuesta("periodo_faltante", op, meta, {}, None, err_ini)

    k_ini, k_fin = _fmt_ts(ts_ini), _fmt_ts(ts_fin)
    u = meta["unidad"]
    valores = {k_ini: _redondear_segun_unidad(v_ini, u), k_fin: _redondear_segun_unidad(v_fin, u)}
    if v_ini == 0:
        return _respuesta("error_metodologico", op, meta, valores, None, f"División por cero: el valor inicial en {k_ini} es 0.")

    var_pct = ((v_fin - v_ini) / abs(v_ini)) * 100.0
    res = {
        "periodo_inicio": k_ini,
        "valor_inicio": _redondear_segun_unidad(v_ini, u),
        "periodo_fin": k_fin,
        "valor_fin": _redondear_segun_unidad(v_fin, u),
        "variacion_porcentual": _r2(var_pct),
        "diferencia_absoluta": _r2(v_fin - v_ini),
    }
    return _respuesta("ok", op, meta, valores, res)


def variacion_periodo_anterior(
    id_serie: Any,
    p_fin: Optional[str] = None,
    desde: Optional[str] = None,
    hasta: Optional[str] = None
) -> Dict[str, Any]:
    """5. Variación porcentual respecto al período inmediato anterior: ((valor(t) - valor(t-1)) / |valor(t-1)|) * 100."""
    op = "variacion_periodo_anterior"
    s, meta, err = _cargar_serie_limpia(id_serie)
    if err:
        return _respuesta("sin_datos", op, meta, {}, None, err)

    if desde or hasta:
        s_rango, err_r = _filtrar_rango(s, meta, desde, hasta)
        if err_r:
            return _respuesta("periodo_faltante", op, meta, {}, None, err_r)
    else:
        s_rango = s

    ts_fin, v_fin, err_fin = _ubicar_periodo(s, p_fin or hasta, meta, por_defecto="ultimo")
    if err_fin:
        return _respuesta("periodo_faltante", op, meta, {}, None, err_fin)

    pos = int(np.where(s.index == ts_fin)[0][-1])
    if pos == 0:
        return _respuesta("periodo_faltante", op, meta, {_fmt_ts(ts_fin): _r2(v_fin)}, None, f"No existe período previo a {_fmt_ts(ts_fin)} en BCEData para {meta['nombre']}.")

    ts_ant = s.index[pos - 1]
    v_ant = float(s.iloc[pos - 1])
    k_ant, k_fin = _fmt_ts(ts_ant), _fmt_ts(ts_fin)
    u = meta["unidad"]
    valores = {k_ant: _redondear_segun_unidad(v_ant, u), k_fin: _redondear_segun_unidad(v_fin, u)}
    if v_ant == 0:
        return _respuesta("error_metodologico", op, meta, valores, None, f"División por cero: el valor en {k_ant} es 0.")

    var_pct = ((v_fin - v_ant) / abs(v_ant)) * 100.0
    res = {
        "periodo_anterior": k_ant,
        "valor_anterior": _redondear_segun_unidad(v_ant, u),
        "periodo_actual": k_fin,
        "valor_actual": _redondear_segun_unidad(v_fin, u),
        "variacion_porcentual": _r2(var_pct),
        "diferencia_absoluta": _r2(v_fin - v_ant),
    }
    if (desde or hasta) and len(s_rango) >= 2:
        serie_pct = (s.pct_change() * 100.0).reindex(s_rango.index).dropna().tail(10)
        res["serie_variacion_porcentual"] = {_fmt_ts(i): _r2(v) for i, v in serie_pct.items()}
    return _respuesta("ok", op, meta, valores, res)


def variacion_interanual(
    id_serie: Any,
    p_fin: Optional[str] = None,
    desde: Optional[str] = None,
    hasta: Optional[str] = None
) -> Dict[str, Any]:
    """6. Variación porcentual interanual respecto al mismo período del año anterior."""
    op = "variacion_interanual"
    s, meta, err = _cargar_serie_limpia(id_serie)
    if err:
        return _respuesta("sin_datos", op, meta, {}, None, err)

    lag = _inferir_frecuencia_anual_lag(s, meta)
    ts_fin, v_fin, err_fin = _ubicar_periodo(s, p_fin or hasta, meta, por_defecto="ultimo")
    if err_fin:
        return _respuesta("periodo_faltante", op, meta, {}, None, err_fin)

    pos = int(np.where(s.index == ts_fin)[0][-1])
    if pos < lag:
        return _respuesta("periodo_faltante", op, meta, {_fmt_ts(ts_fin): _r2(v_fin)}, None, f"No existe observación interanual previa (rezago={lag}) para {_fmt_ts(ts_fin)} en {meta['nombre']}.")

    ts_base = s.index[pos - lag]
    v_base = float(s.iloc[pos - lag])
    k_base, k_fin = _fmt_ts(ts_base), _fmt_ts(ts_fin)
    u = meta["unidad"]
    valores = {k_base: _redondear_segun_unidad(v_base, u), k_fin: _redondear_segun_unidad(v_fin, u)}
    if v_base == 0:
        return _respuesta("error_metodologico", op, meta, valores, None, f"División por cero: el valor base en {k_base} es 0.")

    var_pct = ((v_fin - v_base) / abs(v_base)) * 100.0
    res = {
        "periodo_base_interanual": k_base,
        "valor_base": _redondear_segun_unidad(v_base, u),
        "periodo_actual": k_fin,
        "valor_actual": _redondear_segun_unidad(v_fin, u),
        "variacion_interanual_pct": _r2(var_pct),
        "diferencia_interanual": _r2(v_fin - v_base),
        "rezago_periodos": lag,
    }
    if desde or hasta:
        s_rango, err_r = _filtrar_rango(s, meta, desde, hasta)
        if not err_r and not s_rango.empty:
            s_yoy = (s.pct_change(lag) * 100.0).reindex(s_rango.index).dropna().tail(10)
            res["serie_variacion_interanual_pct"] = {_fmt_ts(i): _r2(v) for i, v in s_yoy.items()}
    return _respuesta("ok", op, meta, valores, res)


def variacion_acumulada_anio(
    id_serie: Any,
    p_fin: Optional[str] = None
) -> Dict[str, Any]:
    """7. Variación porcentual acumulada en el año (respecto al cierre de diciembre del año previo)."""
    op = "variacion_acumulada_anio"
    s, meta, err = _cargar_serie_limpia(id_serie)
    if err:
        return _respuesta("sin_datos", op, meta, {}, None, err)

    ts_fin, v_fin, err_fin = _ubicar_periodo(s, p_fin, meta, por_defecto="ultimo")
    if err_fin:
        return _respuesta("periodo_faltante", op, meta, {}, None, err_fin)

    anio_actual = ts_fin.year
    s_prev = s[s.index.year == (anio_actual - 1)]
    if not s_prev.empty:
        ts_ref = s_prev.index[-1]
        v_ref = float(s_prev.iloc[-1])
    else:
        s_curr = s[s.index.year == anio_actual]
        if len(s_curr) < 2:
            return _respuesta("periodo_faltante", op, meta, {_fmt_ts(ts_fin): _r2(v_fin)}, None, f"No existe cierre del año {anio_actual - 1} para calcular la variación acumulada en {anio_actual}.")
        ts_ref = s_curr.index[0]
        v_ref = float(s_curr.iloc[0])

    k_ref, k_fin = _fmt_ts(ts_ref), _fmt_ts(ts_fin)
    u = meta["unidad"]
    valores = {k_ref: _redondear_segun_unidad(v_ref, u), k_fin: _redondear_segun_unidad(v_fin, u)}
    if v_ref == 0:
        return _respuesta("error_metodologico", op, meta, valores, None, f"División por cero: el valor de referencia en {k_ref} es 0.")

    var_acum = ((v_fin - v_ref) / abs(v_ref)) * 100.0
    res = {
        "anio": anio_actual,
        "periodo_referencia": k_ref,
        "valor_referencia": _redondear_segun_unidad(v_ref, u),
        "periodo_corte": k_fin,
        "valor_corte": _redondear_segun_unidad(v_fin, u),
        "variacion_acumulada_pct": _r2(var_acum),
        "diferencia_acumulada": _r2(v_fin - v_ref),
    }
    return _respuesta("ok", op, meta, valores, res)


def variacion_anualizada(
    id_serie: Any,
    p_fin: Optional[str] = None,
    ventana: int = 1
) -> Dict[str, Any]:
    """8. Tasa de variación anualizada compuesta: ((valor(t) / valor(t - ventana)) ** (periodos_anuales / ventana) - 1) * 100."""
    op = "variacion_anualizada"
    s, meta, err = _cargar_serie_limpia(id_serie)
    if err:
        return _respuesta("sin_datos", op, meta, {}, None, err)

    if _es_tasa_variacion_pib_subanual(meta):
        return _respuesta(
            "error_metodologico", op, meta, {}, None,
            "Error metodológico: No se debe anualizar ni promediar la tasa de variación trimestral del Cuadro 95 para reportar crecimiento anual del PIB. Consulte el Cuadro 90 (Cuentas Nacionales Anuales)."
        )

    per_anuales = _inferir_frecuencia_anual_lag(s, meta)
    v_win = max(1, int(ventana or 1))
    ts_fin, v_fin, err_fin = _ubicar_periodo(s, p_fin, meta, por_defecto="ultimo")
    if err_fin:
        return _respuesta("periodo_faltante", op, meta, {}, None, err_fin)

    pos = int(np.where(s.index == ts_fin)[0][-1])
    if pos < v_win:
        return _respuesta("periodo_faltante", op, meta, {_fmt_ts(ts_fin): _r2(v_fin)}, None, f"No existen {v_win} períodos previos a {_fmt_ts(ts_fin)} en {meta['nombre']}.")

    ts_ini = s.index[pos - v_win]
    v_ini = float(s.iloc[pos - v_win])
    k_ini, k_fin = _fmt_ts(ts_ini), _fmt_ts(ts_fin)
    u = meta["unidad"]
    valores = {k_ini: _redondear_segun_unidad(v_ini, u), k_fin: _redondear_segun_unidad(v_fin, u)}
    if v_ini <= 0 or v_fin <= 0:
        return _respuesta("error_metodologico", op, meta, valores, None, "La variación anualizada compuesta requiere valores estrictamente positivos en ambos períodos.")

    tasa_anualizada = ((v_fin / v_ini) ** (float(per_anuales) / float(v_win)) - 1.0) * 100.0
    res = {
        "periodo_inicio": k_ini,
        "valor_inicio": _redondear_segun_unidad(v_ini, u),
        "periodo_fin": k_fin,
        "valor_fin": _redondear_segun_unidad(v_fin, u),
        "ventana_periodos": v_win,
        "periodos_por_anio": per_anuales,
        "variacion_anualizada_pct": _r2(tasa_anualizada),
    }
    return _respuesta("ok", op, meta, valores, res)


def tasa_crecimiento_compuesto_anual(
    id_serie: Any,
    p_inicio: Optional[str] = None,
    p_fin: Optional[str] = None
) -> Dict[str, Any]:
    """9. Tasa de crecimiento anual compuesta (CAGR): ((valor_fin / valor_inicio) ** (1 / n_anios) - 1) * 100."""
    op = "tasa_crecimiento_compuesto_anual"
    s, meta, err = _cargar_serie_limpia(id_serie)
    if err:
        return _respuesta("sin_datos", op, meta, {}, None, err)

    ts_fin, v_fin, err_fin = _ubicar_periodo(s, p_fin, meta, por_defecto="ultimo")
    if err_fin:
        return _respuesta("periodo_faltante", op, meta, {}, None, err_fin)

    ts_ini, v_ini, err_ini = _ubicar_periodo(s, p_inicio, meta, por_defecto="primero")
    if err_ini:
        return _respuesta("periodo_faltante", op, meta, {}, None, err_ini)

    k_ini, k_fin = _fmt_ts(ts_ini), _fmt_ts(ts_fin)
    u = meta["unidad"]
    valores = {k_ini: _redondear_segun_unidad(v_ini, u), k_fin: _redondear_segun_unidad(v_fin, u)}

    n_anios = (ts_fin - ts_ini).days / 365.25
    if n_anios <= 0:
        return _respuesta("error_metodologico", op, meta, valores, None, f"El período final ({k_fin}) debe ser posterior al período inicial ({k_ini}).")
    if v_ini <= 0 or v_fin <= 0:
        return _respuesta("error_metodologico", op, meta, valores, None, "El cálculo de CAGR requiere valores positivos en el período inicial y final.")

    cagr = ((v_fin / v_ini) ** (1.0 / n_anios) - 1.0) * 100.0
    res = {
        "periodo_inicio": k_ini,
        "valor_inicio": _redondear_segun_unidad(v_ini, u),
        "periodo_fin": k_fin,
        "valor_fin": _redondear_segun_unidad(v_fin, u),
        "anios_transcurridos": _r2(n_anios),
        "cagr_porcentual": _r2(cagr),
        "variacion_acumulada_total_pct": _r2(((v_fin - v_ini) / abs(v_ini)) * 100.0),
    }
    return _respuesta("ok", op, meta, valores, res)


def aceleracion_desaceleracion(
    id_serie: Any,
    p_fin: Optional[str] = None
) -> Dict[str, Any]:
    """10. Aceleración o desaceleración del ritmo de variación (segunda diferencia en puntos porcentuales)."""
    op = "aceleracion_desaceleracion"
    s, meta, err = _cargar_serie_limpia(id_serie)
    if err:
        return _respuesta("sin_datos", op, meta, {}, None, err)

    ts_fin, v_fin, err_fin = _ubicar_periodo(s, p_fin, meta, por_defecto="ultimo")
    if err_fin:
        return _respuesta("periodo_faltante", op, meta, {}, None, err_fin)

    pos = int(np.where(s.index == ts_fin)[0][-1])
    uni_norm = normalize_text(meta.get("unidad", ""))
    es_tasa_directa = "porcentaje" in uni_norm or "variacion" in uni_norm

    if es_tasa_directa:
        if pos < 1:
            return _respuesta("periodo_faltante", op, meta, {_fmt_ts(ts_fin): _r2(v_fin)}, None, "Se requieren al menos 2 períodos para evaluar aceleración.")
        ts_prev = s.index[pos - 1]
        tasa_actual = v_fin
        tasa_previa = float(s.iloc[pos - 1])
        valores = {_fmt_ts(ts_prev): _r2(tasa_previa), _fmt_ts(ts_fin): _r2(tasa_actual)}
    else:
        if pos < 2:
            return _respuesta("periodo_faltante", op, meta, {_fmt_ts(ts_fin): _r2(v_fin)}, None, "Se requieren al menos 3 períodos de nivel para evaluar aceleración del crecimiento.")
        ts_1, ts_2 = s.index[pos - 1], s.index[pos - 2]
        v_1, v_2 = float(s.iloc[pos - 1]), float(s.iloc[pos - 2])
        if v_1 == 0 or v_2 == 0:
            return _respuesta("error_metodologico", op, meta, {}, None, "División por cero al calcular tasas de variación consecutivas.")
        tasa_actual = ((v_fin - v_1) / abs(v_1)) * 100.0
        tasa_previa = ((v_1 - v_2) / abs(v_2)) * 100.0
        ts_prev = ts_1
        u = meta["unidad"]
        valores = {
            _fmt_ts(ts_2): _redondear_segun_unidad(v_2, u),
            _fmt_ts(ts_1): _redondear_segun_unidad(v_1, u),
            _fmt_ts(ts_fin): _redondear_segun_unidad(v_fin, u),
        }

    cambio_ritmo_pp = tasa_actual - tasa_previa
    estado = "aceleracion" if cambio_ritmo_pp > 0.01 else ("desaceleracion" if cambio_ritmo_pp < -0.01 else "estable")
    res = {
        "periodo_previo": _fmt_ts(ts_prev),
        "tasa_previa_pct": _r2(tasa_previa),
        "periodo_actual": _fmt_ts(ts_fin),
        "tasa_actual_pct": _r2(tasa_actual),
        "cambio_ritmo_puntos_porcentuales": _r2(cambio_ritmo_pp),
        "diagnostico": estado,
    }
    return _respuesta("ok", op, meta, valores, res)


# =====================================================================
# BLOQUE B: ACUMULADOS Y FRECUENCIA (4 FUNCIONES)
# =====================================================================
def acumulado_anio_corrido(
    id_serie: Any,
    p_fin: Optional[str] = None
) -> Dict[str, Any]:
    """11. Acumulado en lo que va del año (YTD: suma y promedio del año hasta p_fin) comparado con igual tramo del año previo."""
    op = "acumulado_anio_corrido"
    s, meta, err = _cargar_serie_limpia(id_serie)
    if err:
        return _respuesta("sin_datos", op, meta, {}, None, err)

    if _es_tasa_variacion_pib_subanual(meta):
        return _respuesta(
            "error_metodologico", op, meta, {}, None,
            "Error metodológico: No se debe acumular ni promediar tasas trimestrales del PIB (Cuadro 95). Consulte las series anuales en el Cuadro 90."
        )

    ts_fin, _, err_fin = _ubicar_periodo(s, p_fin, meta, por_defecto="ultimo")
    if err_fin:
        return _respuesta("periodo_faltante", op, meta, {}, None, err_fin)

    anio = ts_fin.year
    mes_corte = ts_fin.month
    s_ytd = s[(s.index.year == anio) & (s.index.month <= mes_corte)]
    if s_ytd.empty:
        return _respuesta("periodo_faltante", op, meta, {}, None, f"No existen datos en el año {anio} para {meta['nombre']}.")

    s_ytd_prev = s[(s.index.year == (anio - 1)) & (s.index.month <= mes_corte)]
    u = meta["unidad"]
    valores = _dict_valores_compacto(s_ytd, u, max_items=12)

    suma_act = float(s_ytd.sum())
    prom_act = float(s_ytd.mean())
    res: Dict[str, Any] = {
        "anio": anio,
        "hasta_periodo": _fmt_ts(s_ytd.index[-1]),
        "observaciones_anio_corrido": len(s_ytd),
        "suma_acumulada_ytd": _r2(suma_act),
        "promedio_ytd": _r2(prom_act),
        "unidad": u,
    }
    if not s_ytd_prev.empty and len(s_ytd_prev) == len(s_ytd):
        suma_prev = float(s_ytd_prev.sum())
        prom_prev = float(s_ytd_prev.mean())
        res["suma_acumulada_ytd_anio_anterior"] = _r2(suma_prev)
        res["promedio_ytd_anio_anterior"] = _r2(prom_prev)
        if suma_prev != 0:
            res["variacion_interanual_acumulado_pct"] = _r2(((suma_act - suma_prev) / abs(suma_prev)) * 100.0)
    return _respuesta("ok", op, meta, valores, res)


def suma_movil(
    id_serie: Any,
    ventana: int = 12,
    p_fin: Optional[str] = None,
    desde: Optional[str] = None,
    hasta: Optional[str] = None
) -> Dict[str, Any]:
    """12. Suma móvil de 'ventana' períodos consecutivos (ej. acumulado móvil de 12 meses o 4 trimestres)."""
    op = "suma_movil"
    s, meta, err = _cargar_serie_limpia(id_serie)
    if err:
        return _respuesta("sin_datos", op, meta, {}, None, err)

    if _es_tasa_variacion_pib_subanual(meta):
        return _respuesta(
            "error_metodologico", op, meta, {}, None,
            "Error metodológico: No se deben sumar tasas de variación porcentual trimestrales (Cuadro 95)."
        )

    v_win = max(1, int(ventana or 12))
    ts_fin, _, err_fin = _ubicar_periodo(s, p_fin or hasta, meta, por_defecto="ultimo")
    if err_fin:
        return _respuesta("periodo_faltante", op, meta, {}, None, err_fin)

    s_hasta = s[s.index <= ts_fin]
    if len(s_hasta) < v_win:
        return _respuesta("error_metodologico", op, meta, _dict_valores_compacto(s_hasta, meta["unidad"]), None, f"La serie tiene {len(s_hasta)} observaciones hasta {_fmt_ts(ts_fin)}, insuficiente para ventana={v_win}.")

    tramo = s_hasta.tail(v_win)
    u = meta["unidad"]
    valores = _dict_valores_compacto(tramo, u, max_items=12)
    s_roll = s_hasta.rolling(v_win).sum().dropna()
    res = {
        "ventana": v_win,
        "periodo_corte": _fmt_ts(ts_fin),
        "suma_movil_actual": _r2(tramo.sum()),
        "suma_movil_anterior": _r2(s_roll.iloc[-2]) if len(s_roll) >= 2 else None,
        "ultimos_valores_suma_movil": {_fmt_ts(i): _r2(v) for i, v in s_roll.tail(6).items()},
        "unidad": u,
    }
    return _respuesta("ok", op, meta, valores, res)


def promedio_movil(
    id_serie: Any,
    ventana: int = 12,
    p_fin: Optional[str] = None,
    desde: Optional[str] = None,
    hasta: Optional[str] = None
) -> Dict[str, Any]:
    """13. Promedio móvil simple de 'ventana' períodos."""
    op = "promedio_movil"
    s, meta, err = _cargar_serie_limpia(id_serie)
    if err:
        return _respuesta("sin_datos", op, meta, {}, None, err)

    if _es_tasa_variacion_pib_subanual(meta):
        return _respuesta(
            "error_metodologico", op, meta, {}, None,
            "Error metodológico: Está prohibido promediar variaciones trimestrales del PIB (Cuadro 95) para estimar el crecimiento anual. Consulte directamente el Cuadro 90 (Cuentas Nacionales Anuales)."
        )

    v_win = max(1, int(ventana or 12))
    ts_fin, _, err_fin = _ubicar_periodo(s, p_fin or hasta, meta, por_defecto="ultimo")
    if err_fin:
        return _respuesta("periodo_faltante", op, meta, {}, None, err_fin)

    s_hasta = s[s.index <= ts_fin]
    if len(s_hasta) < v_win:
        return _respuesta("error_metodologico", op, meta, _dict_valores_compacto(s_hasta, meta["unidad"]), None, f"Observaciones insuficientes ({len(s_hasta)}) para ventana={v_win}.")

    tramo = s_hasta.tail(v_win)
    u = meta["unidad"]
    valores = _dict_valores_compacto(tramo, u, max_items=12)
    s_roll = s_hasta.rolling(v_win).mean().dropna()
    res = {
        "ventana": v_win,
        "periodo_corte": _fmt_ts(ts_fin),
        "promedio_movil_actual": _redondear_segun_unidad(tramo.mean(), u),
        "promedio_movil_anterior": _redondear_segun_unidad(s_roll.iloc[-2], u) if len(s_roll) >= 2 else None,
        "ultimos_valores_promedio_movil": {_fmt_ts(i): _redondear_segun_unidad(v, u) for i, v in s_roll.tail(6).items()},
        "unidad": u,
    }
    return _respuesta("ok", op, meta, valores, res)


def agregar_frecuencia(
    id_serie: Any,
    metodo: str = "promedio",
    desde: Optional[str] = None,
    hasta: Optional[str] = None
) -> Dict[str, Any]:
    """14. Agrega una serie a frecuencia anual respetando estrictamente 'suma', 'promedio', 'ultimo', 'primero'."""
    op = "agregar_frecuencia"
    s, meta, err = _cargar_serie_limpia(id_serie)
    if err:
        return _respuesta("sin_datos", op, meta, {}, None, err)

    # Bloqueo metodológico estricto: prohibido promediar/sumar variaciones trimestrales del PIB para crecimiento anual
    if _es_tasa_variacion_pib_subanual(meta):
        return _respuesta(
            "error_metodologico", op, meta, {}, None,
            "Error metodológico: Nunca se debe promediar ni sumar la variación de los 4 trimestres (Cuadro 95) para reportar el crecimiento anual del PIB. "
            "Para crecimiento o nivel anual del PIB utilice las series anuales del Cuadro 90 ('Crecimiento Anual del PIB Real (Cuadro 90)' o 'Producto Interno Bruto (PIB) Real Anual (Volúmenes Encadenados 2018=100)')."
        )

    if desde or hasta:
        s, err_r = _filtrar_rango(s, meta, desde, hasta)
        if err_r:
            return _respuesta("periodo_faltante", op, meta, {}, None, err_r)

    m_norm = normalize_text(metodo or "promedio")
    g = s.groupby(s.index.year)
    if m_norm in ("suma", "suma anual", "sum"):
        s_ag = g.sum()
        m_usado = "suma"
    elif m_norm in ("promedio", "promedio anual", "media", "mean"):
        s_ag = g.mean()
        m_usado = "promedio"
    elif m_norm in ("ultimo", "fin", "fin anual", "cierre", "last"):
        s_ag = g.last()
        m_usado = "ultimo"
    elif m_norm in ("primero", "inicio", "first"):
        s_ag = g.first()
        m_usado = "primero"
    else:
        return _respuesta("error_metodologico", op, meta, {}, None, f"Método de agregación '{metodo}' inválido. Use 'suma', 'promedio', 'ultimo' o 'primero'.")

    u = meta["unidad"]
    s_tail = s_ag.tail(15)
    valores_anuales = {str(int(yr)): _redondear_segun_unidad(val, u) for yr, val in s_tail.items()}
    res = {
        "metodo_agregacion": m_usado,
        "anios_calculados": len(s_ag),
        "primer_anio": str(int(s_ag.index[0])),
        "ultimo_anio": str(int(s_ag.index[-1])),
        "ultimo_valor_anual": _redondear_segun_unidad(s_ag.iloc[-1], u),
        "serie_anual": valores_anuales,
        "unidad": u,
    }
    return _respuesta("ok", op, meta, valores_anuales, res)


# =====================================================================
# BLOQUE C: MULTISERIE Y ESTRUCTURA (10 FUNCIONES)
# =====================================================================
def _alinear_dos_series(
    id_serie_a: Any,
    id_serie_b: Any,
    desde: Optional[str] = None,
    hasta: Optional[str] = None,
    p_inicio: Optional[str] = None,
    p_fin: Optional[str] = None,
) -> Tuple[Optional[pd.DataFrame], List[Dict[str, Any]], Optional[str], Optional[str]]:
    s_a, meta_a, err_a = _cargar_serie_limpia(id_serie_a)
    s_b, meta_b, err_b = _cargar_serie_limpia(id_serie_b)
    metas = [meta_a, meta_b]
    if err_a:
        return None, metas, "sin_datos", err_a
    if err_b:
        return None, metas, "sin_datos", err_b

    frec_a = normalize_text(meta_a.get("frecuencia", ""))
    frec_b = normalize_text(meta_b.get("frecuencia", ""))
    if frec_a and frec_b and frec_a != frec_b:
        return (
            None,
            metas,
            "error_metodologico",
            f"Incompatibilidad de frecuencias: '{meta_a['nombre']}' es {meta_a['frecuencia']} y '{meta_b['nombre']}' es {meta_b['frecuencia']}. "
            "Ambas series deben tener la misma frecuencia (ej. ambas Mensual). Invoca buscar_series para elegir series de igual periodicidad."
        )

    d_eff = desde or p_inicio
    h_eff = hasta or p_fin
    if d_eff or h_eff:
        s_a, err_ra = _filtrar_rango(s_a, meta_a, d_eff, h_eff)
        if err_ra:
            return None, metas, "periodo_faltante", err_ra
        s_b, err_rb = _filtrar_rango(s_b, meta_b, d_eff, h_eff)
        if err_rb:
            return None, metas, "periodo_faltante", err_rb

    # Alineación canónica por frecuencia para cruzar períodos comunes entre cuadros distintos
    if "mensual" in frec_a or "mensual" in frec_b:
        sa_norm = s_a.groupby(s_a.index.to_period("M")).last()
        sa_norm.index = sa_norm.index.to_timestamp(how="start")
        sb_norm = s_b.groupby(s_b.index.to_period("M")).last()
        sb_norm.index = sb_norm.index.to_timestamp(how="start")
        df = pd.concat([sa_norm.rename("a"), sb_norm.rename("b")], axis=1).dropna().sort_index()
    elif "trimestral" in frec_a or "trimestral" in frec_b:
        sa_norm = s_a.groupby(s_a.index.to_period("Q")).last()
        sa_norm.index = sa_norm.index.to_timestamp(how="end").normalize()
        sb_norm = s_b.groupby(s_b.index.to_period("Q")).last()
        sb_norm.index = sb_norm.index.to_timestamp(how="end").normalize()
        df = pd.concat([sa_norm.rename("a"), sb_norm.rename("b")], axis=1).dropna().sort_index()
    elif "anual" in frec_a or "anual" in frec_b:
        sa_norm = s_a.groupby(s_a.index.year).last()
        sa_norm.index = pd.to_datetime([f"{int(y)}-12-31" for y in sa_norm.index])
        sb_norm = s_b.groupby(s_b.index.year).last()
        sb_norm.index = pd.to_datetime([f"{int(y)}-12-31" for y in sb_norm.index])
        df = pd.concat([sa_norm.rename("a"), sb_norm.rename("b")], axis=1).dropna().sort_index()
    else:
        df = pd.concat([s_a.rename("a"), s_b.rename("b")], axis=1).dropna().sort_index()

    if df.empty:
        return None, metas, "periodo_faltante", f"No existen períodos comunes entre '{meta_a['nombre']}' y '{meta_b['nombre']}' en el rango solicitado."

    return df, metas, None, None


def saldo_o_brecha(
    id_serie_a: Any,
    id_serie_b: Any,
    p_inicio: Optional[str] = None,
    p_fin: Optional[str] = None,
    desde: Optional[str] = None,
    hasta: Optional[str] = None
) -> Dict[str, Any]:
    """15. Saldo o brecha entre dos series: Serie_A(t) - Serie_B(t)."""
    op = "saldo_o_brecha"
    df, metas, st_err, msg_err = _alinear_dos_series(id_serie_a, id_serie_b, desde, hasta, p_inicio, p_fin)
    if st_err:
        return _respuesta(st_err, op, metas, {}, None, msg_err)

    brecha = df["a"] - df["b"]
    ult_idx = df.index[-1]
    k_ult = _fmt_ts(ult_idx)
    v_a, v_b, v_br = float(df["a"].iloc[-1]), float(df["b"].iloc[-1]), float(brecha.iloc[-1])

    valores = {
        k_ult: {
            metas[0]["nombre"]: _r2(v_a),
            metas[1]["nombre"]: _r2(v_b),
            "saldo_o_brecha": _r2(v_br),
        }
    }
    res = {
        "ultimo_periodo": k_ult,
        "valor_serie_a": _r2(v_a),
        "valor_serie_b": _r2(v_b),
        "saldo_o_brecha_actual": _r2(v_br),
        "saldo_promedio_rango": _r2(brecha.mean()),
        "saldo_acumulado_rango": _r2(brecha.sum()),
        "ultimos_saldos": {_fmt_ts(i): _r2(v) for i, v in brecha.tail(10).items()},
    }
    return _respuesta("ok", op, metas, valores, res)


def ratio_entre_series(
    id_serie_a: Any,
    id_serie_b: Any,
    p_inicio: Optional[str] = None,
    p_fin: Optional[str] = None,
    desde: Optional[str] = None,
    hasta: Optional[str] = None
) -> Dict[str, Any]:
    """16. Ratio o cociente entre dos series: Serie_A(t) / Serie_B(t) (4 decimales)."""
    op = "ratio_entre_series"
    df, metas, st_err, msg_err = _alinear_dos_series(id_serie_a, id_serie_b, desde, hasta, p_inicio, p_fin)
    if st_err:
        return _respuesta(st_err, op, metas, {}, None, msg_err)

    if (df["b"] == 0).any():
        return _respuesta("error_metodologico", op, metas, {}, None, f"División por cero: la serie denominador '{metas[1]['nombre']}' contiene valores iguales a 0.")

    ratios = df["a"] / df["b"]
    ult_idx = df.index[-1]
    k_ult = _fmt_ts(ult_idx)
    valores = {
        k_ult: {
            metas[0]["nombre"]: _r2(df["a"].iloc[-1]),
            metas[1]["nombre"]: _r2(df["b"].iloc[-1]),
        }
    }
    res = {
        "ultimo_periodo": k_ult,
        "ratio_actual": _r4(ratios.iloc[-1]),
        "ratio_promedio": _r4(ratios.mean()),
        "ratio_minimo": _r4(ratios.min()),
        "ratio_maximo": _r4(ratios.max()),
        "ultimos_ratios": {_fmt_ts(i): _r4(v) for i, v in ratios.tail(10).items()},
    }
    return _respuesta("ok", op, metas, valores, res)


def participacion_porcentual(
    id_serie_a: Any,
    id_serie_b: Any,
    p_inicio: Optional[str] = None,
    p_fin: Optional[str] = None,
    desde: Optional[str] = None,
    hasta: Optional[str] = None
) -> Dict[str, Any]:
    """17. Participación porcentual de la serie A dentro del total B: (Serie_A(t) / Serie_B(t)) * 100."""
    op = "participacion_porcentual"
    df, metas, st_err, msg_err = _alinear_dos_series(id_serie_a, id_serie_b, desde, hasta, p_inicio, p_fin)
    if st_err:
        return _respuesta(st_err, op, metas, {}, None, msg_err)

    if (df["b"] == 0).any():
        return _respuesta("error_metodologico", op, metas, {}, None, f"División por cero: la serie total '{metas[1]['nombre']}' tiene valor 0.")

    part = (df["a"] / df["b"]) * 100.0
    ult_idx = df.index[-1]
    k_ult = _fmt_ts(ult_idx)
    valores = {
        k_ult: {
            metas[0]["nombre"]: _r2(df["a"].iloc[-1]),
            metas[1]["nombre"]: _r2(df["b"].iloc[-1]),
        }
    }
    res = {
        "ultimo_periodo": k_ult,
        "participacion_actual_pct": _r2(part.iloc[-1]),
        "participacion_promedio_pct": _r2(part.mean()),
        "ultimas_participaciones_pct": {_fmt_ts(i): _r2(v) for i, v in part.tail(10).items()},
    }
    return _respuesta("ok", op, metas, valores, res)


def contribucion_al_crecimiento(
    id_serie_a: Any,
    id_serie_b: Any,
    p_inicio: Optional[str] = None,
    p_fin: Optional[str] = None
) -> Dict[str, Any]:
    """18. Contribución en puntos porcentuales del componente A al crecimiento del agregado B: ((A_1 - A_0) / |B_0|) * 100."""
    op = "contribucion_al_crecimiento"
    s_a, meta_a, err_a = _cargar_serie_limpia(id_serie_a)
    s_b, meta_b, err_b = _cargar_serie_limpia(id_serie_b)
    metas = [meta_a, meta_b]
    if err_a:
        return _respuesta("sin_datos", op, metas, {}, None, err_a)
    if err_b:
        return _respuesta("sin_datos", op, metas, {}, None, err_b)

    ts_fin_a, a_1, err_fa = _ubicar_periodo(s_a, p_fin, meta_a, por_defecto="ultimo")
    if err_fa:
        return _respuesta("periodo_faltante", op, metas, {}, None, err_fa)
    ts_ini_a, a_0, err_ia = _ubicar_periodo(s_a, p_inicio, meta_a, por_defecto="penultimo")
    if err_ia:
        return _respuesta("periodo_faltante", op, metas, {}, None, err_ia)

    ts_fin_b, b_1, err_fb = _ubicar_periodo(s_b, p_fin or _fmt_ts(ts_fin_a), meta_b, por_defecto="ultimo")
    if err_fb:
        return _respuesta("periodo_faltante", op, metas, {}, None, err_fb)
    ts_ini_b, b_0, err_ib = _ubicar_periodo(s_b, p_inicio or _fmt_ts(ts_ini_a), meta_b, por_defecto="penultimo")
    if err_ib:
        return _respuesta("periodo_faltante", op, metas, {}, None, err_ib)

    k_ini, k_fin = _fmt_ts(ts_ini_a), _fmt_ts(ts_fin_a)
    valores = {
        k_ini: {meta_a["nombre"]: _r2(a_0), meta_b["nombre"]: _r2(b_0)},
        k_fin: {meta_a["nombre"]: _r2(a_1), meta_b["nombre"]: _r2(b_1)},
    }
    if b_0 == 0 or a_0 == 0:
        return _respuesta("error_metodologico", op, metas, valores, None, "División por cero en el período base.")

    incidencia_pp = ((a_1 - a_0) / abs(b_0)) * 100.0
    crec_total_b = ((b_1 - b_0) / abs(b_0)) * 100.0
    crec_comp_a = ((a_1 - a_0) / abs(a_0)) * 100.0
    res = {
        "periodo_base": k_ini,
        "periodo_final": k_fin,
        "crecimiento_componente_a_pct": _r2(crec_comp_a),
        "crecimiento_total_b_pct": _r2(crec_total_b),
        "contribucion_puntos_porcentuales": _r2(incidencia_pp),
        "peso_en_periodo_base_pct": _r2((a_0 / b_0) * 100.0),
    }
    return _respuesta("ok", op, metas, valores, res)


def indice_base_100(
    ids_series: Union[str, List[str], Any],
    periodo_base: Optional[str] = None,
    desde: Optional[str] = None,
    hasta: Optional[str] = None
) -> Dict[str, Any]:
    """19. Reexpresa una o varias series en Índice Base 100 (periodo_base = 100.0000)."""
    op = "indice_base_100"
    lista_ids = [ids_series] if isinstance(ids_series, str) else list(ids_series)
    if not lista_ids:
        return _respuesta("sin_datos", op, [], {}, None, "Debe proporcionar al menos una serie.")

    metas = []
    valores_base = {}
    resultados_series = {}

    for sid in lista_ids:
        s, meta, err = _cargar_serie_limpia(sid)
        metas.append(meta)
        if err:
            return _respuesta("sin_datos", op, metas, {}, None, err)
        if desde or hasta:
            s_sub, err_r = _filtrar_rango(s, meta, desde, hasta)
            if err_r:
                return _respuesta("periodo_faltante", op, metas, {}, None, err_r)
        else:
            s_sub = s

        ts_b, v_b, err_b = _ubicar_periodo(s, periodo_base, meta, por_defecto="primero")
        if err_b:
            return _respuesta("periodo_faltante", op, metas, {}, None, err_b)
        if v_b == 0:
            return _respuesta("error_metodologico", op, metas, {}, None, f"El valor en el período base {_fmt_ts(ts_b)} para '{meta['nombre']}' es 0.")

        s_idx = (s_sub / abs(v_b)) * 100.0
        k_base = _fmt_ts(ts_b)
        k_ult = _fmt_ts(s_sub.index[-1])
        valores_base[meta["nombre"]] = {k_base: _r2(v_b), k_ult: _r2(s_sub.iloc[-1])}
        resultados_series[meta["nombre"]] = {
            "periodo_base": k_base,
            "valor_original_base": _r2(v_b),
            "ultimo_periodo": k_ult,
            "indice_base_100_actual": _r4(s_idx.iloc[-1]),
            "ultimos_indices_base_100": {_fmt_ts(i): _r4(v) for i, v in s_idx.tail(8).items()},
        }

    meta_out = metas[0] if len(metas) == 1 else metas
    res_out = resultados_series[metas[0]["nombre"]] if len(metas) == 1 else resultados_series
    return _respuesta("ok", op, meta_out, valores_base, res_out)


def deflactar_serie(
    id_serie_nominal: Any,
    id_serie_indice: Any,
    periodo_base: Optional[str] = None,
    desde: Optional[str] = None,
    hasta: Optional[str] = None,
    p_inicio: Optional[str] = None,
    p_fin: Optional[str] = None,
) -> Dict[str, Any]:
    """20. Deflacta una serie nominal (A) usando un índice de precios (B) aplicando Real(t) = (Nominal(t) / Indice(t)) * 100."""
    op = "deflactar_serie"
    df, metas, st_err, msg_err = _alinear_dos_series(id_serie_nominal, id_serie_indice, desde, hasta, p_inicio, p_fin)
    if st_err:
        return _respuesta(st_err, op, metas, {}, None, msg_err)

    if (df["b"] <= 0).any():
        return _respuesta("error_metodologico", op, metas, {}, None, "El índice deflactor debe contener valores estrictamente positivos.")

    # Fórmula estándar solicitada: (Nominal / Indice) * 100
    serie_real = (df["a"] / df["b"]) * 100.0
    k_ini, k_ult = _fmt_ts(df.index[0]), _fmt_ts(df.index[-1])

    valores = {
        _fmt_ts(i): {
            "nominal": _r2(df["a"].loc[i]),
            "indice": _r4(df["b"].loc[i]),
            "real_deflactado": _r2(serie_real.loc[i]),
        }
        for i in df.tail(12).index
    }
    if k_ini not in valores:
        valores = {
            k_ini: {
                "nominal": _r2(df["a"].iloc[0]),
                "indice": _r4(df["b"].iloc[0]),
                "real_deflactado": _r2(serie_real.iloc[0]),
            },
            **valores,
        }

    var_nom_pct = ((df["a"].iloc[-1] - df["a"].iloc[0]) / abs(df["a"].iloc[0])) * 100.0 if df["a"].iloc[0] != 0 and len(df) > 1 else None
    var_real_pct = ((serie_real.iloc[-1] - serie_real.iloc[0]) / abs(serie_real.iloc[0])) * 100.0 if serie_real.iloc[0] != 0 and len(df) > 1 else None

    res: Dict[str, Any] = {
        "formula_aplicada": "(Nominal / Indice) * 100",
        "periodos_comunes_alineados": len(df),
        "desde": k_ini,
        "hasta": k_ult,
        "primer_periodo": {
            "periodo": k_ini,
            "valor_nominal": _r2(df["a"].iloc[0]),
            "valor_indice": _r4(df["b"].iloc[0]),
            "valor_real_deflactado": _r2(serie_real.iloc[0]),
        },
        "ultimo_periodo": k_ult,
        "valor_nominal_actual": _r2(df["a"].iloc[-1]),
        "valor_indice_actual": _r4(df["b"].iloc[-1]),
        "valor_real_actual": _r2(serie_real.iloc[-1]),
        "promedio_nominal_rango": _r2(df["a"].mean()),
        "promedio_real_rango": _r2(serie_real.mean()),
        "suma_nominal_rango": _r2(df["a"].sum()),
        "suma_real_rango": _r2(serie_real.sum()),
        "variacion_nominal_acumulada_rango_pct": _r2(var_nom_pct),
        "variacion_real_acumulada_rango_pct": _r2(var_real_pct),
        "ultimos_valores_reales": {_fmt_ts(i): _r2(v) for i, v in serie_real.tail(12).items()},
    }

    if periodo_base and str(periodo_base).strip() not in ("", "100"):
        s_b_full, _, _ = _cargar_serie_limpia(id_serie_indice)
        ts_base, idx_base_val, err_b = _ubicar_periodo(s_b_full, periodo_base, metas[1])
        if err_b:
            return _respuesta("periodo_faltante", op, metas, {}, None, err_b)
        serie_reexp = (df["a"] / df["b"]) * idx_base_val
        res["periodo_base_especifico"] = _fmt_ts(ts_base)
        res["valor_indice_en_periodo_base"] = _r4(idx_base_val)
        res["valor_real_reexpresado_periodo_base_actual"] = _r2(serie_reexp.iloc[-1])

    return _respuesta("ok", op, metas, valores, res)


def deflactor_implicito(
    id_serie_nominal: Any,
    id_serie_real: Any,
    desde: Optional[str] = None,
    hasta: Optional[str] = None
) -> Dict[str, Any]:
    """21. Calcula el Deflactor Implícito: Deflactor(t) = (Nominal(t) / Real(t)) * 100 y su variación porcentual."""
    op = "deflactor_implicito"
    df, metas, st_err, msg_err = _alinear_dos_series(id_serie_nominal, id_serie_real, desde, hasta)
    if st_err:
        return _respuesta(st_err, op, metas, {}, None, msg_err)

    if (df["b"] == 0).any():
        return _respuesta("error_metodologico", op, metas, {}, None, "La serie en términos reales contiene valores iguales a 0.")

    deflactor = (df["a"] / df["b"]) * 100.0
    var_def = deflactor.pct_change() * 100.0
    k_ult = _fmt_ts(df.index[-1])
    valores = {
        k_ult: {
            "nominal": _r2(df["a"].iloc[-1]),
            "real": _r2(df["b"].iloc[-1]),
            "deflactor_implicito": _r4(deflactor.iloc[-1]),
        }
    }
    res = {
        "ultimo_periodo": k_ult,
        "deflactor_actual": _r4(deflactor.iloc[-1]),
        "variacion_deflactor_ultimo_periodo_pct": _r2(var_def.iloc[-1]) if len(var_def.dropna()) >= 1 else None,
        "ultimos_deflactores": {_fmt_ts(i): _r4(v) for i, v in deflactor.tail(10).items()},
    }
    return _respuesta("ok", op, metas, valores, res)


def correlacion_entre_series(
    id_serie_a: Any,
    id_serie_b: Any,
    desde: Optional[str] = None,
    hasta: Optional[str] = None,
    rezago: int = 0
) -> Dict[str, Any]:
    """22. Correlación de Pearson y Spearman entre dos series en su tramo común (con rezago opcional en B)."""
    op = "correlacion_entre_series"
    df, metas, st_err, msg_err = _alinear_dos_series(id_serie_a, id_serie_b, desde, hasta)
    if st_err:
        return _respuesta(st_err, op, metas, {}, None, msg_err)

    lag = int(rezago or 0)
    if lag != 0:
        df = df.copy()
        df["b"] = df["b"].shift(lag)
        df = df.dropna()

    if len(df) < 3:
        return _respuesta("error_metodologico", op, metas, {}, None, f"Se requieren al menos 3 observaciones simultáneas para calcular correlación (encontradas: {len(df)}).")

    if df["a"].std() == 0 or df["b"].std() == 0:
        return _respuesta("error_metodologico", op, metas, {}, None, "Una de las series es constante (varianza cero); la correlación no está definida.")

    pearson = float(df["a"].corr(df["b"], method="pearson"))
    spearman = float(df["a"].rolling(len(df)).corr(df["b"]).iloc[-1]) if False else float(df["a"].rank().corr(df["b"].rank(), method="pearson"))

    k_ini, k_ult = _fmt_ts(df.index[0]), _fmt_ts(df.index[-1])
    valores = {
        k_ini: {metas[0]["nombre"]: _r2(df["a"].iloc[0]), metas[1]["nombre"]: _r2(df["b"].iloc[0])},
        k_ult: {metas[0]["nombre"]: _r2(df["a"].iloc[-1]), metas[1]["nombre"]: _r2(df["b"].iloc[-1])},
    }
    res = {
        "desde": k_ini,
        "hasta": k_ult,
        "observaciones_comunes": len(df),
        "rezago_aplicado_en_b": lag,
        "correlacion_pearson": _r4(pearson),
        "correlacion_spearman": _r4(spearman),
        "r_cuadrado": _r4(pearson ** 2),
    }
    return _respuesta("ok", op, metas, valores, res)


def elasticidad_arco(
    id_serie_a: Any,
    id_serie_b: Any,
    p_inicio: Optional[str] = None,
    p_fin: Optional[str] = None
) -> Dict[str, Any]:
    """23. Elasticidad arco (punto medio) de la serie A respecto a la serie B entre p_inicio y p_fin."""
    op = "elasticidad_arco"
    s_a, meta_a, err_a = _cargar_serie_limpia(id_serie_a)
    s_b, meta_b, err_b = _cargar_serie_limpia(id_serie_b)
    metas = [meta_a, meta_b]
    if err_a:
        return _respuesta("sin_datos", op, metas, {}, None, err_a)
    if err_b:
        return _respuesta("sin_datos", op, metas, {}, None, err_b)

    ts_fa, a_1, err_fa = _ubicar_periodo(s_a, p_fin, meta_a, por_defecto="ultimo")
    if err_fa:
        return _respuesta("periodo_faltante", op, metas, {}, None, err_fa)
    ts_ia, a_0, err_ia = _ubicar_periodo(s_a, p_inicio, meta_a, por_defecto="penultimo")
    if err_ia:
        return _respuesta("periodo_faltante", op, metas, {}, None, err_ia)

    ts_fb, b_1, err_fb = _ubicar_periodo(s_b, p_fin or _fmt_ts(ts_fa), meta_b, por_defecto="ultimo")
    if err_fb:
        return _respuesta("periodo_faltante", op, metas, {}, None, err_fb)
    ts_ib, b_0, err_ib = _ubicar_periodo(s_b, p_inicio or _fmt_ts(ts_ia), meta_b, por_defecto="penultimo")
    if err_ib:
        return _respuesta("periodo_faltante", op, metas, {}, None, err_ib)

    k_ini, k_fin = _fmt_ts(ts_ia), _fmt_ts(ts_fa)
    valores = {
        k_ini: {meta_a["nombre"]: _r2(a_0), meta_b["nombre"]: _r2(b_0)},
        k_fin: {meta_a["nombre"]: _r2(a_1), meta_b["nombre"]: _r2(b_1)},
    }
    prom_a = (a_1 + a_0) / 2.0
    prom_b = (b_1 + b_0) / 2.0
    if prom_a == 0 or prom_b == 0 or (b_1 - b_0) == 0:
        return _respuesta("error_metodologico", op, metas, valores, None, "División por cero o cambio nulo en la variable explicativa B.")

    pct_arco_a = ((a_1 - a_0) / prom_a) * 100.0
    pct_arco_b = ((b_1 - b_0) / prom_b) * 100.0
    elast = pct_arco_a / pct_arco_b
    res = {
        "periodo_inicio": k_ini,
        "periodo_fin": k_fin,
        "elasticidad_arco": _r4(elast),
        "variacion_arco_a_pct": _r2(pct_arco_a),
        "variacion_arco_b_pct": _r2(pct_arco_b),
    }
    return _respuesta("ok", op, metas, valores, res)


def indice_concentracion_hhi(
    ids_series: List[Any],
    periodo: Optional[str] = None
) -> Dict[str, Any]:
    """24. Índice de Concentración de Herfindahl-Hirschman (HHI) entre múltiples componentes en un período."""
    op = "indice_concentracion_hhi"
    if not ids_series or len(ids_series) < 2:
        return _respuesta("error_metodologico", op, [], {}, None, "Se requieren al menos 2 series componentes para calcular el índice HHI.")

    metas = []
    valores_comp = {}
    periodo_ref = None

    for sid in ids_series:
        s, meta, err = _cargar_serie_limpia(sid)
        metas.append(meta)
        if err:
            return _respuesta("sin_datos", op, metas, {}, None, err)
        ts_p, v_p, err_p = _ubicar_periodo(s, periodo, meta, por_defecto="ultimo")
        if err_p:
            return _respuesta("periodo_faltante", op, metas, {}, None, err_p)
        if v_p < 0:
            return _respuesta("error_metodologico", op, metas, {}, None, f"El componente '{meta['nombre']}' tiene valor negativo ({v_p}); HHI requiere montos no negativos.")
        periodo_ref = periodo_ref or _fmt_ts(ts_p)
        valores_comp[meta["nombre"]] = _r2(v_p)

    total = sum(valores_comp.values())
    if total <= 0:
        return _respuesta("error_metodologico", op, metas, valores_comp, None, "La suma total de los componentes es 0; no se puede calcular participaciones.")

    participaciones = {k: _r2((v / total) * 100.0) for k, v in valores_comp.items()}
    hhi_10000 = sum(((v / total) * 100.0) ** 2 for v in valores_comp.values())
    hhi_norm = hhi_10000 / 10000.0
    clasificacion = "baja concentracion" if hhi_10000 < 1500 else ("concentracion moderada" if hhi_10000 <= 2500 else "alta concentracion")

    res = {
        "periodo_evaluado": periodo_ref,
        "numero_componentes": len(valores_comp),
        "suma_total_componentes": _r2(total),
        "participaciones_pct": participaciones,
        "hhi_escala_10000": _r2(hhi_10000),
        "hhi_normalizado_0_1": _r4(hhi_norm),
        "clasificacion": clasificacion,
    }
    return _respuesta("ok", op, metas, {periodo_ref: valores_comp}, res)


# =====================================================================
# BLOQUE D: ESTADÍSTICA Y EXTREMOS (5 FUNCIONES)
# =====================================================================
def resumen_estadistico_completo(
    id_serie: Any,
    desde: Optional[str] = None,
    hasta: Optional[str] = None,
    p_inicio: Optional[str] = None,
    p_fin: Optional[str] = None
) -> Dict[str, Any]:
    """25. Resumen estadístico descriptivo completo de una serie en un período o rango."""
    op = "resumen_estadistico_completo"
    s, meta, err = _cargar_serie_limpia(id_serie)
    if err:
        return _respuesta("sin_datos", op, meta, {}, None, err)

    d_eff = desde or p_inicio
    h_eff = hasta or p_fin

    # Si pidió un único período puntual (p_inicio sin p_fin, o p_inicio == p_fin)
    if p_inicio and not p_fin and not desde and not hasta:
        ts_p, v_p, err_p = _ubicar_periodo(s, p_inicio, meta)
        if err_p:
            return _respuesta("periodo_faltante", op, meta, {}, None, err_p)
        k_p = _fmt_ts(ts_p)
        u = meta["unidad"]
        val_r = _redondear_segun_unidad(v_p, u)
        return _respuesta("ok", op, meta, {k_p: val_r}, {"periodo": k_p, "valor": val_r, "unidad": u})

    if d_eff or h_eff:
        s, err_r = _filtrar_rango(s, meta, d_eff, h_eff)
        if err_r:
            return _respuesta("periodo_faltante", op, meta, {}, None, err_r)

    u = meta["unidad"]
    idx_min, idx_max = s.idxmin(), s.idxmax()
    media = float(s.mean())
    std = float(s.std()) if len(s) > 1 else 0.0
    cv = (std / abs(media)) * 100.0 if media != 0 and len(s) > 1 else None

    valores = _dict_valores_compacto(s, u, max_items=12)
    valores[_fmt_ts(s.index[0])] = _redondear_segun_unidad(s.iloc[0], u)
    valores[_fmt_ts(idx_min)] = _redondear_segun_unidad(s.min(), u)
    valores[_fmt_ts(idx_max)] = _redondear_segun_unidad(s.max(), u)

    res = {
        "observaciones": len(s),
        "desde": _fmt_ts(s.index[0]),
        "hasta": _fmt_ts(s.index[-1]),
        "primero": {"periodo": _fmt_ts(s.index[0]), "valor": _redondear_segun_unidad(s.iloc[0], u)},
        "ultimo": {"periodo": _fmt_ts(s.index[-1]), "valor": _redondear_segun_unidad(s.iloc[-1], u)},
        "media": _redondear_segun_unidad(media, u),
        "mediana": _redondear_segun_unidad(s.median(), u),
        "desviacion_estandar": _r2(std),
        "coeficiente_variacion_pct": _r2(cv),
        "minimo": {"periodo": _fmt_ts(idx_min), "valor": _redondear_segun_unidad(s.min(), u)},
        "maximo": {"periodo": _fmt_ts(idx_max), "valor": _redondear_segun_unidad(s.max(), u)},
        "percentil_25": _redondear_segun_unidad(s.quantile(0.25), u),
        "percentil_75": _redondear_segun_unidad(s.quantile(0.75), u),
        "unidad": u,
    }
    return _respuesta("ok", op, meta, valores, res)


def ranking_periodos(
    id_serie: Any,
    n: int = 5,
    orden: str = "desc",
    metodo: Optional[str] = None,
    desde: Optional[str] = None,
    hasta: Optional[str] = None
) -> Dict[str, Any]:
    """26. Ranking de los N períodos o años con mayor ('desc') o menor ('asc') valor."""
    op = "ranking_periodos"
    s, meta, err = _cargar_serie_limpia(id_serie)
    if err:
        return _respuesta("sin_datos", op, meta, {}, None, err)

    if desde or hasta:
        s, err_r = _filtrar_rango(s, meta, desde, hasta)
        if err_r:
            return _respuesta("periodo_faltante", op, meta, {}, None, err_r)

    if metodo and normalize_text(metodo) not in ("ninguna", "ninguno", ""):
        if _es_tasa_variacion_pib_subanual(meta):
            return _respuesta(
                "error_metodologico", op, meta, {}, None,
                "Error metodológico: No se deben promediar ni sumar variaciones trimestrales del PIB (Cuadro 95) para construir un ranking anual. Use 'Crecimiento Anual del PIB Real (Cuadro 90)'."
            )
        m_norm = normalize_text(metodo)
        g = s.groupby(s.index.year)
        if m_norm in ("suma", "suma anual"):
            s_work = g.sum()
        elif m_norm in ("ultimo", "fin", "fin anual"):
            s_work = g.last()
        elif m_norm in ("primero", "inicio"):
            s_work = g.first()
        else:
            s_work = g.mean()
        es_anualizado = True
    else:
        s_work = s
        es_anualizado = False

    n_top = max(1, min(int(n or 5), 25))
    asc = normalize_text(orden) == "asc"
    ranked = s_work.sort_values(ascending=asc).head(n_top)
    u = meta["unidad"]
    valores = {(str(int(i)) if es_anualizado else _fmt_ts(i)): _redondear_segun_unidad(v, u) for i, v in ranked.items()}
    lista_rk = [
        {"posicion": idx + 1, "periodo": k, "valor": val}
        for idx, (k, val) in enumerate(valores.items())
    ]
    res = {
        "orden": "menor_a_mayor" if asc else "mayor_a_menor",
        "top_n": n_top,
        "agregacion_aplicada": metodo or "ninguna",
        "ranking": lista_rk,
        "unidad": u,
    }
    return _respuesta("ok", op, meta, valores, res)


def rachas_y_distancia_extremos(
    id_serie: Any,
    desde: Optional[str] = None,
    hasta: Optional[str] = None
) -> Dict[str, Any]:
    """27. Calcula rachas consecutivas al alza/baja y distancia actual respecto al máximo y mínimo histórico."""
    op = "rachas_y_distancia_extremos"
    s, meta, err = _cargar_serie_limpia(id_serie)
    if err:
        return _respuesta("sin_datos", op, meta, {}, None, err)

    if desde or hasta:
        s, err_r = _filtrar_rango(s, meta, desde, hasta)
        if err_r:
            return _respuesta("periodo_faltante", op, meta, {}, None, err_r)

    u = meta["unidad"]
    v_ult = float(s.iloc[-1])
    k_ult = _fmt_ts(s.index[-1])
    idx_max, idx_min = s.idxmax(), s.idxmin()
    v_max, v_min = float(s.max()), float(s.min())

    # Racha de variaciones consecutivas del mismo signo
    diffs = s.diff().dropna()
    racha_dir = 0
    tipo_racha = "estable"
    if not diffs.empty:
        signo_ult = 1 if diffs.iloc[-1] > 0 else (-1 if diffs.iloc[-1] < 0 else 0)
        tipo_racha = "al_alza" if signo_ult > 0 else ("a_la_baja" if signo_ult < 0 else "sin_cambio")
        for d_val in reversed(diffs.values):
            sg = 1 if d_val > 0 else (-1 if d_val < 0 else 0)
            if sg == signo_ult and sg != 0:
                racha_dir += 1
            else:
                break

    valores = {
        _fmt_ts(idx_min): _redondear_segun_unidad(v_min, u),
        _fmt_ts(idx_max): _redondear_segun_unidad(v_max, u),
        k_ult: _redondear_segun_unidad(v_ult, u),
    }
    res = {
        "ultimo_periodo": k_ult,
        "ultimo_valor": _redondear_segun_unidad(v_ult, u),
        "racha_consecutiva_actual": {"periodos": racha_dir, "direccion": tipo_racha},
        "maximo_historico": {
            "periodo": _fmt_ts(idx_max),
            "valor": _redondear_segun_unidad(v_max, u),
            "diferencia_vs_maximo": _r2(v_ult - v_max),
            "distancia_porcentual_vs_maximo": _r2(((v_ult - v_max) / abs(v_max)) * 100.0) if v_max != 0 else None,
        },
        "minimo_historico": {
            "periodo": _fmt_ts(idx_min),
            "valor": _redondear_segun_unidad(v_min, u),
            "diferencia_vs_minimo": _r2(v_ult - v_min),
            "distancia_porcentual_vs_minimo": _r2(((v_ult - v_min) / abs(v_min)) * 100.0) if v_min != 0 else None,
        },
    }
    return _respuesta("ok", op, meta, valores, res)


def volatilidad_movil(
    id_serie: Any,
    ventana: int = 12,
    desde: Optional[str] = None,
    hasta: Optional[str] = None
) -> Dict[str, Any]:
    """28. Volatilidad móvil (desviación estándar móvil de 'ventana' períodos)."""
    op = "volatilidad_movil"
    s, meta, err = _cargar_serie_limpia(id_serie)
    if err:
        return _respuesta("sin_datos", op, meta, {}, None, err)

    if desde or hasta:
        s, err_r = _filtrar_rango(s, meta, desde, hasta)
        if err_r:
            return _respuesta("periodo_faltante", op, meta, {}, None, err_r)

    v_win = max(2, int(ventana or 12))
    if len(s) < v_win:
        return _respuesta("error_metodologico", op, meta, _dict_valores_compacto(s, meta["unidad"]), None, f"Se requieren al menos {v_win} observaciones para calcular volatilidad móvil.")

    vol = s.rolling(v_win).std().dropna()
    u = meta["unidad"]
    valores = _dict_valores_compacto(s.tail(v_win), u, max_items=12)
    res = {
        "ventana": v_win,
        "ultimo_periodo": _fmt_ts(vol.index[-1]),
        "volatilidad_actual": _r2(vol.iloc[-1]),
        "volatilidad_promedio_historica": _r2(vol.mean()),
        "maxima_volatilidad": {"periodo": _fmt_ts(vol.idxmax()), "valor": _r2(vol.max())},
        "minima_volatilidad": {"periodo": _fmt_ts(vol.idxmin()), "valor": _r2(vol.min())},
        "ultimas_volatilidades": {_fmt_ts(i): _r2(v) for i, v in vol.tail(6).items()},
    }
    return _respuesta("ok", op, meta, valores, res)


def detectar_atipicos(
    id_serie: Any,
    desde: Optional[str] = None,
    hasta: Optional[str] = None
) -> Dict[str, Any]:
    """29. Detecta valores atípicos (outliers) mediante puntaje Z (|Z| >= 2.0) y rango intercuartílico (IQR)."""
    op = "detectar_atipicos"
    s, meta, err = _cargar_serie_limpia(id_serie)
    if err:
        return _respuesta("sin_datos", op, meta, {}, None, err)

    if desde or hasta:
        s, err_r = _filtrar_rango(s, meta, desde, hasta)
        if err_r:
            return _respuesta("periodo_faltante", op, meta, {}, None, err_r)

    if len(s) < 5:
        return _respuesta("error_metodologico", op, meta, _dict_valores_compacto(s, meta["unidad"]), None, "Se requieren al menos 5 observaciones para detección estadística de atípicos.")

    media, std = float(s.mean()), float(s.std())
    if std == 0:
        return _respuesta("error_metodologico", op, meta, {}, None, "La serie tiene varianza cero (sin dispersión).")

    q1, q3 = float(s.quantile(0.25)), float(s.quantile(0.75))
    iqr = q3 - q1
    lim_inf, lim_sup = q1 - 1.5 * iqr, q3 + 1.5 * iqr

    z_scores = (s - media) / std
    mask_out = (z_scores.abs() >= 2.0) | (s < lim_inf) | (s > lim_sup)
    s_out = s[mask_out]
    u = meta["unidad"]

    # Ordenar por magnitud de Z-score y mostrar máximo 12 atípicos más extremos
    z_out = z_scores[mask_out].abs().sort_values(ascending=False).head(12)
    atipicos_lista = []
    valores_usados = {}
    for idx_ts in z_out.index:
        v_raw = float(s.loc[idx_ts])
        z_val = float(z_scores.loc[idx_ts])
        k_p = _fmt_ts(idx_ts)
        valores_usados[k_p] = _redondear_segun_unidad(v_raw, u)
        atipicos_lista.append({
            "periodo": k_p,
            "valor": _redondear_segun_unidad(v_raw, u),
            "z_score": _r2(z_val),
            "tipo": "pico_alto" if z_val > 0 else "caida_atipica",
        })

    res = {
        "total_observaciones_evaluadas": len(s),
        "media_referencia": _redondear_segun_unidad(media, u),
        "desviacion_estandar": _r2(std),
        "umbral_iqr_inferior": _redondear_segun_unidad(lim_inf, u),
        "umbral_iqr_superior": _redondear_segun_unidad(lim_sup, u),
        "total_atipicos_detectados": len(s_out),
        "atipicos_principales": atipicos_lista,
    }
    return _respuesta("ok", op, meta, valores_usados, res)


# =====================================================================
# BLOQUE E: COYUNTURA Y ESTACIONALIDAD (2 FUNCIONES)
# =====================================================================
def comparar_subperiodos(
    id_serie: Any,
    rangos_json: Union[str, List[Dict[str, Any]], Dict[str, Any]],
    metodos: Optional[List[str]] = None
) -> Dict[str, Any]:
    """30. Compara estadísticas clave de una serie a través de múltiples tramos temporales (ej. gobiernos, décadas, crisis)."""
    op = "comparar_subperiodos"
    s, meta, err = _cargar_serie_limpia(id_serie)
    if err:
        return _respuesta("sin_datos", op, meta, {}, None, err)

    # Parsear rangos_json de forma flexible (JSON, lista de dicts, dict o texto "2007-2017, 2018-2023")
    tramos: List[Dict[str, str]] = []
    if isinstance(rangos_json, str):
        raw_str = rangos_json.strip()
        try:
            parsed = json.loads(raw_str)
        except Exception:
            parsed = None
        if parsed is None:
            for parte in re.split(r"[;,|]", raw_str):
                m = re.search(r"(\d{4}(?:-\d{2})?)\s*(?:a|-|al|hasta|:)\s*(\d{4}(?:-\d{2})?)", parte)
                if m:
                    tramos.append({"nombre": parte.strip(), "desde": m.group(1), "hasta": m.group(2)})
    else:
        parsed = rangos_json

    if isinstance(parsed, list):
        for item in parsed:
            if isinstance(item, dict):
                d = str(item.get("desde") or item.get("inicio") or item.get("start") or "")
                h = str(item.get("hasta") or item.get("fin") or item.get("end") or "")
                nom = str(item.get("nombre") or item.get("etiqueta") or f"{d} a {h}")
                if d and h:
                    tramos.append({"nombre": nom, "desde": d, "hasta": h})
            elif isinstance(item, (list, tuple)) and len(item) >= 2:
                tramos.append({"nombre": f"{item[0]}-{item[1]}", "desde": str(item[0]), "hasta": str(item[1])})
    elif isinstance(parsed, dict):
        for k, v in parsed.items():
            if isinstance(v, (list, tuple)) and len(v) >= 2:
                tramos.append({"nombre": str(k), "desde": str(v[0]), "hasta": str(v[1])})
            elif isinstance(v, dict):
                d = str(v.get("desde") or v.get("inicio") or "")
                h = str(v.get("hasta") or v.get("fin") or "")
                if d and h:
                    tramos.append({"nombre": str(k), "desde": d, "hasta": h})

    if not tramos:
        return _respuesta(
            "error_metodologico", op, meta, {}, None,
            "Formato de 'rangos_json' inválido. Use p.ej. '[{\"nombre\": \"2007-2017\", \"desde\": \"2007\", \"hasta\": \"2017\"}]' o '2007-2017, 2018-2024'."
        )

    u = meta["unidad"]
    comparativa = {}
    valores_usados = {}
    for tr in tramos:
        nom_tr = tr["nombre"]
        sub, err_sub = _filtrar_rango(s, meta, tr["desde"], tr["hasta"])
        if err_sub or sub.empty:
            comparativa[nom_tr] = {
                "status_tramo": "periodo_faltante",
                "mensaje": f"No existen datos disponibles en BCEData para {meta['nombre']} en {tr['desde']}–{tr['hasta']}."
            }
            continue
        k_i, k_f = _fmt_ts(sub.index[0]), _fmt_ts(sub.index[-1])
        v_i, v_f = float(sub.iloc[0]), float(sub.iloc[-1])
        valores_usados[nom_tr] = {
            k_i: _redondear_segun_unidad(v_i, u),
            k_f: _redondear_segun_unidad(v_f, u),
            "promedio": _redondear_segun_unidad(sub.mean(), u),
        }
        comparativa[nom_tr] = {
            "desde": k_i,
            "hasta": k_f,
            "observaciones": len(sub),
            "promedio": _redondear_segun_unidad(sub.mean(), u),
            "mediana": _redondear_segun_unidad(sub.median(), u),
            "minimo": _redondear_segun_unidad(sub.min(), u),
            "maximo": _redondear_segun_unidad(sub.max(), u),
            "valor_inicial": _redondear_segun_unidad(v_i, u),
            "valor_final": _redondear_segun_unidad(v_f, u),
            "suma_acumulada": _r2(sub.sum()),
            "variacion_tramo_pct": _r2(((v_f - v_i) / abs(v_i)) * 100.0) if v_i != 0 and len(sub) > 1 else None,
        }

    return _respuesta("ok", op, meta, valores_usados, {"tramos_comparados": comparativa, "unidad": u})


def perfil_estacional_por_mes(
    id_serie: Any,
    desde: Optional[str] = None,
    hasta: Optional[str] = None
) -> Dict[str, Any]:
    """31. Perfil estacional histórico agrupado por mes del año (Enero..Diciembre)."""
    op = "perfil_estacional_por_mes"
    s, meta, err = _cargar_serie_limpia(id_serie)
    if err:
        return _respuesta("sin_datos", op, meta, {}, None, err)

    lag = _inferir_frecuencia_anual_lag(s, meta)
    if lag == 1:
        return _respuesta("error_metodologico", op, meta, {}, None, f"La serie '{meta['nombre']}' tiene periodicidad Anual; el perfil estacional por mes solo aplica a series mensuales o trimestrales.")

    if desde or hasta:
        s, err_r = _filtrar_rango(s, meta, desde, hasta)
        if err_r:
            return _respuesta("periodo_faltante", op, meta, {}, None, err_r)

    u = meta["unidad"]
    g_mes = s.groupby(s.index.month)
    medias_mes = g_mes.mean()
    perfil = {}
    valores_usados = {}
    for m_num, val_m in medias_mes.items():
        nom_m = MESES_NOMBRES.get(int(m_num), f"Mes {m_num}")
        sub_m = s[s.index.month == m_num]
        valores_usados[nom_m] = _redondear_segun_unidad(val_m, u)
        perfil[nom_m] = {
            "promedio": _redondear_segun_unidad(val_m, u),
            "mediana": _redondear_segun_unidad(sub_m.median(), u),
            "minimo": _redondear_segun_unidad(sub_m.min(), u),
            "maximo": _redondear_segun_unidad(sub_m.max(), u),
            "observaciones": len(sub_m),
        }

    m_max = int(medias_mes.idxmax())
    m_min = int(medias_mes.idxmin())
    res = {
        "rango_evaluado": f"{_fmt_ts(s.index[0])} a {_fmt_ts(s.index[-1])}",
        "mes_mayor_promedio": {"mes": MESES_NOMBRES.get(m_max, str(m_max)), "promedio": _redondear_segun_unidad(medias_mes.max(), u)},
        "mes_menor_promedio": {"mes": MESES_NOMBRES.get(m_min, str(m_min)), "promedio": _redondear_segun_unidad(medias_mes.min(), u)},
        "perfil_por_mes": perfil,
        "unidad": u,
    }
    return _respuesta("ok", op, meta, valores_usados, res)


# =====================================================================
# CATÁLOGO INTERNO DE LAS 31 FUNCIONES Y DESPACHADORES DE LAS 4 HERRAMIENTAS
# =====================================================================
CATALOGO_OPERACIONES_31 = {
    # Bloque A (10)
    "diferencia_entre_periodos": diferencia_entre_periodos,
    "diferencia_periodo_anterior": diferencia_periodo_anterior,
    "diferencia_interanual": diferencia_interanual,
    "variacion_porcentual_entre_periodos": variacion_porcentual_entre_periodos,
    "variacion_periodo_anterior": variacion_periodo_anterior,
    "variacion_interanual": variacion_interanual,
    "variacion_acumulada_anio": variacion_acumulada_anio,
    "variacion_anualizada": variacion_anualizada,
    "tasa_crecimiento_compuesto_anual": tasa_crecimiento_compuesto_anual,
    "aceleracion_desaceleracion": aceleracion_desaceleracion,
    # Bloque B (4)
    "acumulado_anio_corrido": acumulado_anio_corrido,
    "suma_movil": suma_movil,
    "promedio_movil": promedio_movil,
    "agregar_frecuencia": agregar_frecuencia,
    # Bloque C (10)
    "saldo_o_brecha": saldo_o_brecha,
    "ratio_entre_series": ratio_entre_series,
    "participacion_porcentual": participacion_porcentual,
    "contribucion_al_crecimiento": contribucion_al_crecimiento,
    "indice_base_100": indice_base_100,
    "deflactar_serie": deflactar_serie,
    "deflactor_implicito": deflactor_implicito,
    "correlacion_entre_series": correlacion_entre_series,
    "elasticidad_arco": elasticidad_arco,
    "indice_concentracion_hhi": indice_concentracion_hhi,
    # Bloque D (5)
    "resumen_estadistico_completo": resumen_estadistico_completo,
    "ranking_periodos": ranking_periodos,
    "rachas_y_distancia_extremos": rachas_y_distancia_extremos,
    "volatilidad_movil": volatilidad_movil,
    "detectar_atipicos": detectar_atipicos,
    # Bloque E (2)
    "comparar_subperiodos": comparar_subperiodos,
    "perfil_estacional_por_mes": perfil_estacional_por_mes,
}


def despachar_serie_unica(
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
    """1. Despachador unificado de serie única (Bloques A, B, D, perfil_estacional_por_mes e indice_base_100 individual)."""
    op = normalize_text(operacion).replace(" ", "_")
    alias_map = {
        "resumen": "resumen_estadistico_completo",
        "estadisticas": "resumen_estadistico_completo",
        "consultar": "resumen_estadistico_completo",
        "nivel": "resumen_estadistico_completo",
        "ranking": "ranking_periodos",
        "cagr": "tasa_crecimiento_compuesto_anual",
        "variacion_pct": "variacion_porcentual_entre_periodos",
        "variacion_porcentual": "variacion_porcentual_entre_periodos",
        "diferencia": "diferencia_entre_periodos",
        "ytd": "acumulado_anio_corrido",
        "estacionalidad": "perfil_estacional_por_mes",
        "atipicos": "detectar_atipicos",
        "outliers": "detectar_atipicos",
        "rachas": "rachas_y_distancia_extremos",
        "volatilidad": "volatilidad_movil",
        "base_100": "indice_base_100",
    }
    op = alias_map.get(op, op)

    if op == "diferencia_entre_periodos":
        return diferencia_entre_periodos(id_serie, p_inicio=p_inicio or desde, p_fin=p_fin or hasta)
    if op == "diferencia_periodo_anterior":
        return diferencia_periodo_anterior(id_serie, p_fin=p_fin or hasta, desde=desde, hasta=hasta)
    if op == "diferencia_interanual":
        return diferencia_interanual(id_serie, p_fin=p_fin or hasta, desde=desde, hasta=hasta)
    if op == "variacion_porcentual_entre_periodos":
        return variacion_porcentual_entre_periodos(id_serie, p_inicio=p_inicio or desde, p_fin=p_fin or hasta)
    if op == "variacion_periodo_anterior":
        return variacion_periodo_anterior(id_serie, p_fin=p_fin or hasta, desde=desde, hasta=hasta)
    if op == "variacion_interanual":
        return variacion_interanual(id_serie, p_fin=p_fin or hasta, desde=desde, hasta=hasta)
    if op == "variacion_acumulada_anio":
        return variacion_acumulada_anio(id_serie, p_fin=p_fin or hasta)
    if op == "variacion_anualizada":
        return variacion_anualizada(id_serie, p_fin=p_fin or hasta, ventana=ventana)
    if op == "tasa_crecimiento_compuesto_anual":
        return tasa_crecimiento_compuesto_anual(id_serie, p_inicio=p_inicio or desde, p_fin=p_fin or hasta)
    if op == "aceleracion_desaceleracion":
        return aceleracion_desaceleracion(id_serie, p_fin=p_fin or hasta)
    if op == "acumulado_anio_corrido":
        return acumulado_anio_corrido(id_serie, p_fin=p_fin or hasta)
    if op == "suma_movil":
        return suma_movil(id_serie, ventana=ventana, p_fin=p_fin or hasta, desde=desde, hasta=hasta)
    if op == "promedio_movil":
        return promedio_movil(id_serie, ventana=ventana, p_fin=p_fin or hasta, desde=desde, hasta=hasta)
    if op == "agregar_frecuencia":
        return agregar_frecuencia(id_serie, metodo=metodo or "promedio", desde=desde or p_inicio, hasta=hasta or p_fin)
    if op == "resumen_estadistico_completo":
        return resumen_estadistico_completo(id_serie, desde=desde, hasta=hasta, p_inicio=p_inicio, p_fin=p_fin)
    if op == "ranking_periodos":
        return ranking_periodos(id_serie, n=n, orden=orden, metodo=metodo, desde=desde or p_inicio, hasta=hasta or p_fin)
    if op == "rachas_y_distancia_extremos":
        return rachas_y_distancia_extremos(id_serie, desde=desde or p_inicio, hasta=hasta or p_fin)
    if op == "volatilidad_movil":
        return volatilidad_movil(id_serie, ventana=ventana, desde=desde or p_inicio, hasta=hasta or p_fin)
    if op == "detectar_atipicos":
        return detectar_atipicos(id_serie, desde=desde or p_inicio, hasta=hasta or p_fin)
    if op == "perfil_estacional_por_mes":
        return perfil_estacional_por_mes(id_serie, desde=desde or p_inicio, hasta=hasta or p_fin)
    if op == "indice_base_100":
        return indice_base_100([id_serie], periodo_base=p_inicio, desde=desde, hasta=hasta)
    if op in ("buscar_series", "buscar_indicador", "listar_series"):
        idx = indice_series()
        hallazgos = buscar_en_indice(str(id_serie), idx, limit=max(1, min(int(n or 15), 35)))
        if not hallazgos:
            return _respuesta("sin_datos", "buscar_series", {"nombre": str(id_serie)}, {}, None, f"No se encontraron series en BCEData para '{id_serie}'.")
        metas_h = [
            {
                "nombre": h.get("nombre"),
                "cuadro": f"Cuadro {h.get('id_grupo')} ({h.get('cuadro')})",
                "unidad": h.get("unidad"),
                "frecuencia": h.get("frecuencia"),
                "ruta": h.get("ruta"),
                "clave": h.get("clave"),
                "desde": h.get("desde"),
                "hasta": h.get("hasta"),
            }
            for h in hallazgos
        ]
        vals_h = {
            f"{h.get('nombre')} [{h.get('clave')}]": {str(h.get("ultimo_periodo")): h.get("ultimo_valor")}
            for h in hallazgos
        }
        return _respuesta("ok", "buscar_series", metas_h, vals_h, {"total_encontradas": len(metas_h), "series": metas_h})

    return _respuesta(
        "error_metodologico", op, {"nombre": str(id_serie)}, {}, None,
        f"Operación '{operacion}' no reconocida en operar_serie_unica."
    )


def despachar_dos_series(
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
    """2. Despachador unificado para operaciones de dos series (Bloque C)."""
    op = normalize_text(operacion).replace(" ", "_")
    alias_map = {
        "brecha": "saldo_o_brecha",
        "saldo": "saldo_o_brecha",
        "ratio": "ratio_entre_series",
        "participacion": "participacion_porcentual",
        "contribucion": "contribucion_al_crecimiento",
        "deflactar": "deflactar_serie",
        "deflactor": "deflactor_implicito",
        "correlacion": "correlacion_entre_series",
        "elasticidad": "elasticidad_arco",
    }
    op = alias_map.get(op, op)

    if op == "saldo_o_brecha":
        return saldo_o_brecha(id_serie_a, id_serie_b, p_inicio=p_inicio, p_fin=p_fin, desde=desde, hasta=hasta)
    if op == "ratio_entre_series":
        return ratio_entre_series(id_serie_a, id_serie_b, p_inicio=p_inicio, p_fin=p_fin, desde=desde, hasta=hasta)
    if op == "participacion_porcentual":
        return participacion_porcentual(id_serie_a, id_serie_b, p_inicio=p_inicio, p_fin=p_fin, desde=desde, hasta=hasta)
    if op == "contribucion_al_crecimiento":
        return contribucion_al_crecimiento(id_serie_a, id_serie_b, p_inicio=p_inicio or desde, p_fin=p_fin or hasta)
    if op == "deflactar_serie":
        return deflactar_serie(id_serie_a, id_serie_b, periodo_base=periodo_base, desde=desde, hasta=hasta, p_inicio=p_inicio, p_fin=p_fin)
    if op == "deflactor_implicito":
        return deflactor_implicito(id_serie_a, id_serie_b, desde=desde or p_inicio, hasta=hasta or p_fin)
    if op == "correlacion_entre_series":
        return correlacion_entre_series(id_serie_a, id_serie_b, desde=desde or p_inicio, hasta=hasta or p_fin, rezago=rezago)
    if op == "elasticidad_arco":
        return elasticidad_arco(id_serie_a, id_serie_b, p_inicio=p_inicio or desde, p_fin=p_fin or hasta)
    if op == "indice_base_100":
        return indice_base_100([id_serie_a, id_serie_b], periodo_base=periodo_base or p_inicio, desde=desde, hasta=hasta)

    return _respuesta(
        "error_metodologico", op, [{"nombre": str(id_serie_a)}, {"nombre": str(id_serie_b)}], {}, None,
        f"Operación '{operacion}' no reconocida en operar_dos_series."
    )


def despachar_multiserie(
    ids_series: List[str],
    operacion: str = "indice_base_100",
    periodo_base: Optional[str] = None,
    periodo: Optional[str] = None,
) -> Dict[str, Any]:
    """3. Despachador unificado multiserie (indice_base_100 e indice_concentracion_hhi)."""
    op = normalize_text(operacion).replace(" ", "_")
    if op in ("indice_concentracion_hhi", "hhi", "concentracion"):
        return indice_concentracion_hhi(ids_series, periodo=periodo or periodo_base)
    if op in ("indice_base_100", "base_100"):
        return indice_base_100(ids_series, periodo_base=periodo_base or periodo)

    return _respuesta(
        "error_metodologico", op, [{"nombre": str(s)} for s in (ids_series or [])], {}, None,
        f"Operación '{operacion}' no reconocida en operar_multiserie. Use 'indice_base_100' o 'indice_concentracion_hhi'."
    )


def despachar_tramos_temporales(
    id_serie: str,
    rangos_json: Union[str, List[Dict[str, Any]], Dict[str, Any]],
    metodos: Optional[List[str]] = None,
) -> Dict[str, Any]:
    """4. Despachador de comparación de subperíodos (comparar_subperiodos)."""
    return comparar_subperiodos(id_serie, rangos_json=rangos_json, metodos=metodos)
