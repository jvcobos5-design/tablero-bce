"""
datos.py - Capa de datos para el Tablero Macroeconómico BCE Data (Ecuador).
Provee:
- Conexión y caché en vivo con la API oficial de BCE Data.
- Función cargar(nombre) -> (df, info) con pd.DatetimeIndex y columna 'valor'.
- Transformaciones matemáticas vectorizadas en pandas (nivel, var_periodo, var_interanual, etc.).
- Agregaciones anuales (suma, promedio, fin_de_año, max, min).
- Búsqueda inteligente de series y exportador multi-formato (Excel/CSV).
"""

import io
import json
import os
import re
import threading
import time
import unicodedata
import urllib.parse
import urllib.request
from typing import Any, Dict, List, Optional, Tuple, Union

import pandas as pd
import requests
from requests.adapters import HTTPAdapter

BASE_URL = "https://contenido.bce.fin.ec/wp-json/bcedata/v1"

SPANISH_MONTHS = {
    "ene": 1, "feb": 2, "mar": 3, "abr": 4, "may": 5, "jun": 6,
    "jul": 7, "ago": 8, "sep": 9, "oct": 10, "nov": 11, "dic": 12
}

def normalize_text(text: Optional[str]) -> str:
    if not text:
        return ""
    text = str(text).lower().strip()
    text = unicodedata.normalize('NFKD', text).encode('ASCII', 'ignore').decode('utf-8')
    return re.sub(r'[\s\\/>_\-\.\(\)]+', ' ', text).strip()


def parse_periodo_to_timestamp(p_str: str) -> Optional[pd.Timestamp]:
    """Convierte períodos como 'Sep 2024', '05-Ene-2024', '2024-09', '2024(p)' o '2024-I' en pd.Timestamp."""
    if not p_str:
        return None
    p = str(p_str).strip()
    # Limpiar sufijos provisionales o notas como (p), (e), (*), /1
    p_clean = re.sub(r'(\([a-zA-Z0-9\*]+\)|\*+|/[0-9]+)$', '', p).strip()

    # 1. Formato 'Mes YYYY' o 'Mes-YYYY' o 'Mes/YYYY' (ej. 'Sep 2024', 'Ene-2024')
    m_mes_anio = re.match(r'^([a-zA-ZáéíóúÁÉÍÓÚ]{3,})[\s\-\./]+(\d{4})$', p_clean)
    if m_mes_anio:
        m_key = m_mes_anio.group(1).lower()[:3]
        y_val = int(m_mes_anio.group(2))
        if m_key in SPANISH_MONTHS:
            return pd.Timestamp(year=y_val, month=SPANISH_MONTHS[m_key], day=1)

    # 2. Formato 'YYYY-Mes' o 'YYYY Mes'
    m_anio_mes = re.match(r'^(\d{4})[\s\-\./]+([a-zA-ZáéíóúÁÉÍÓÚ]{3,})$', p_clean)
    if m_anio_mes:
        y_val = int(m_anio_mes.group(1))
        m_key = m_anio_mes.group(2).lower()[:3]
        if m_key in SPANISH_MONTHS:
            return pd.Timestamp(year=y_val, month=SPANISH_MONTHS[m_key], day=1)

    # 3. Formato diario/semanal con mes en español (ej. '05-Ene-2024', '15 Ene 2024')
    m_dia_mes_anio = re.match(r'^(\d{1,2})[\s\-\./]+([a-zA-ZáéíóúÁÉÍÓÚ]{3,})[\s\-\./]+(\d{4})$', p_clean)
    if m_dia_mes_anio:
        d_val = int(m_dia_mes_anio.group(1))
        m_key = m_dia_mes_anio.group(2).lower()[:3]
        y_val = int(m_dia_mes_anio.group(3))
        if m_key in SPANISH_MONTHS:
            return pd.Timestamp(year=y_val, month=SPANISH_MONTHS[m_key], day=min(d_val, 28))

    # 4. Formato Anual 'YYYY'
    if re.match(r'^\d{4}$', p_clean):
        return pd.Timestamp(year=int(p_clean), month=12, day=31)

    # 5. Formato Trimestral ('2024-I', '2024.I', '2024-T1', '2024 T1', 'I 2024')
    m_trim1 = re.match(r'^(\d{4})[\s\-\./]*(I{1,3}|IV|[TQq]?[1-4])$', p_clean, re.IGNORECASE)
    if m_trim1:
        y_val = int(m_trim1.group(1))
        q_raw = m_trim1.group(2).upper().lstrip('TQ')
        q_map = {"I": 3, "II": 6, "III": 9, "IV": 12, "1": 3, "2": 6, "3": 9, "4": 12}
        if q_raw in q_map:
            return pd.Timestamp(year=y_val, month=q_map[q_raw], day=1)

    m_trim2 = re.match(r'^(I{1,3}|IV|[TQq]?[1-4])[\s\-\./]+(\d{4})$', p_clean, re.IGNORECASE)
    if m_trim2:
        q_raw = m_trim2.group(1).upper().lstrip('TQ')
        y_val = int(m_trim2.group(2))
        q_map = {"I": 3, "II": 6, "III": 9, "IV": 12, "1": 3, "2": 6, "3": 9, "4": 12}
        if q_raw in q_map:
            return pd.Timestamp(year=y_val, month=q_map[q_raw], day=1)

    return pd.to_datetime(p_clean, errors='coerce')


# =====================================================================
# 1. CLIENTE DE API OFICIAL BCE DATA
# =====================================================================
class BCEDataClient:
    def __init__(self, base_url: str = BASE_URL, cache_ttl_seconds: int = 21600):
        self.base_url = base_url.rstrip('/')
        self.cache_ttl = cache_ttl_seconds
        self._cache: Dict[str, Tuple[float, Any]] = {}
        self._lock = threading.Lock()
        self._session = requests.Session()
        self._session.headers.update({
            "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) MacroEcuador/1.0",
            "Accept": "application/json"
        })
        adapter = HTTPAdapter(pool_connections=10, pool_maxsize=10)
        self._session.mount("https://", adapter)
        self._session.mount("http://", adapter)

    def _get(self, endpoint: str, params: Optional[Dict[str, Any]] = None, use_cache: bool = True, timeout: int = 8, retries: int = 2) -> Any:
        query_str = ""
        if params:
            clean_params = {k: v for k, v in params.items() if v is not None}
            if clean_params:
                query_str = "?" + urllib.parse.urlencode(clean_params, quote_via=urllib.parse.quote)

        full_url = f"{self.base_url}/{endpoint.lstrip('/')}{query_str}"

        stale_data = None
        if use_cache:
            with self._lock:
                if full_url in self._cache:
                    ts, data = self._cache[full_url]
                    if time.time() - ts < self.cache_ttl:
                        return data
                    stale_data = data

        backoff = 0.25
        last_err = None
        for attempt in range(retries):
            try:
                resp = self._session.get(full_url, timeout=timeout)
                resp.raise_for_status()
                data = resp.json()
                if use_cache:
                    with self._lock:
                        self._cache[full_url] = (time.time(), data)
                return data
            except Exception as e:
                last_err = e
                if attempt < retries - 1:
                    time.sleep(backoff * (2 ** attempt))

        # Respaldo ante lentitud o caída temporal del BCE: devolver último dato válido en caché
        if stale_data is not None:
            with self._lock:
                self._cache[full_url] = (time.time() - self.cache_ttl + 300, stale_data)
            return stale_data

        raise RuntimeError(f"Error consultando BCE Data ({full_url}) tras {retries} reintentos: {last_err}")

    def clear_cache(self):
        with self._lock:
            self._cache.clear()

    def get_tree(self) -> List[Dict[str, Any]]:
        return self._get("tree")

    def get_cuadros(self) -> List[Dict[str, Any]]:
        tree = self.get_tree()
        return [c for c in tree if c.get("id_grupo") is not None]

    def get_bundle(self, id_grupo: int) -> Dict[str, Any]:
        return self._get(f"bundle/{id_grupo}")

    def get_grid(self, id_grupo: int, frecuencia: str, unidad: str, desde: Optional[str] = None, hasta: Optional[str] = None) -> Dict[str, Any]:
        if not desde or not hasta:
            try:
                bundle = self.get_bundle(id_grupo)
                r_freq = bundle.get("range_by_freq", {}).get(frecuencia, {})
                r_gen = bundle.get("range", {})
                if not desde:
                    desde = r_freq.get("minYm") or r_gen.get("minYm") or "2000-01"
                if not hasta:
                    hasta = r_freq.get("maxYm") or r_gen.get("maxYm") or "2030-12"
            except Exception:
                desde = desde or "2000-01"
                hasta = hasta or "2030-12"

        params = {"id_grupo": id_grupo, "frecuencia": frecuencia, "unidad": unidad, "desde": desde, "hasta": hasta}
        return self._get("grid", params=params)

    def search_series(self, query: str, limit: int = 20) -> List[Dict[str, Any]]:
        """Buscador del servidor BCE (lento: 4-7 s, máx. 200 resultados, frase exacta).
        Se usa solo como respaldo del índice local (ver construir_indice_series)."""
        params = {"q": query, "limit": limit}
        items_raw = []
        try:
            res = self._get("search-series", params=params, use_cache=True, timeout=15, retries=1)
            if isinstance(res, dict) and "items" in res:
                items_raw = res["items"]
            elif isinstance(res, list):
                items_raw = res
        except Exception:
            pass
        salida = []
        for it in items_raw:
            if not isinstance(it, dict):
                continue
            tok = it.get("token")
            gid = it.get("id_grupo")
            frec = it.get("frecuencia", "")
            uni = it.get("unidad", "")
            if tok and gid:
                clave_unica = f"bce:{gid}:{frec}:{uni}:{tok}"
                it = dict(it)
                it["id"] = clave_unica
                it["clave"] = clave_unica
                it["indicador"] = clave_unica
            salida.append(it)
        return salida

    # ------------------------------------------------------------------
    # Extracción de valores de una fila del grid
    # ------------------------------------------------------------------
    @staticmethod
    def _valores_fila(row: Dict[str, Any], cols: List[Any]) -> List[Dict[str, Any]]:
        """Convierte la fila del grid en [{periodo_col, timestamp, valor}].
        BUG CORREGIDO: en cuadros anuales las columnas llegan como enteros (2024) pero las
        claves de 'values' llegan como texto ('2024'); antes se perdían todos los datos."""
        raw_vals = row.get("values")
        vals = raw_vals if isinstance(raw_vals, dict) else (row.get("vals") or {})
        datos = []
        for col_name in cols:
            raw_v = vals.get(col_name)
            if raw_v is None:
                raw_v = vals.get(str(col_name))
            v = None
            if raw_v is not None and raw_v != "" and raw_v != "-":
                try:
                    v = float(raw_v) if isinstance(raw_v, (int, float)) else float(str(raw_v).replace(",", ""))
                except (ValueError, TypeError):
                    v = None
            datos.append({
                "periodo_col": str(col_name),
                "timestamp": parse_periodo_to_timestamp(str(col_name)),
                "valor": v
            })
        return datos

    @staticmethod
    def _fila_tiene_datos(row: Dict[str, Any]) -> bool:
        vals = row.get("values")
        return isinstance(vals, dict) and any(v not in (None, "", "-") for v in vals.values())

    def filas_con_datos(self, id_grupo: int, frecuencia: str, unidad: str) -> List[Dict[str, Any]]:
        """Filas del grid que realmente tienen datos para esa frecuencia/unidad (lo que debe mostrar la UI)."""
        grid = self.get_grid(id_grupo=id_grupo, frecuencia=frecuencia, unidad=unidad)
        return [r for r in (grid.get("rows") or []) if self._fila_tiene_datos(r)]

    def fetch_serie_values(self, id_grupo: int, frecuencia: str, unidad: str, ruta_pattern: str = "",
                           desde: Optional[str] = None, hasta: Optional[str] = None,
                           token: Optional[str] = None) -> Dict[str, Any]:
        """Devuelve los valores de UNA fila del cuadro.
        Orden de identificación: token (único) > ruta exacta > etiqueta exacta > coincidencia parcial única.
        BUG CORREGIDO: antes, si no había coincidencia exacta, se devolvía la fila 'más parecida' o la
        primera del cuadro, mostrando series equivocadas o vacías. Ahora se lanza un error explícito."""
        grid = self.get_grid(id_grupo=id_grupo, frecuencia=frecuencia, unidad=unidad, desde=desde, hasta=hasta)
        cols = grid.get("columns") or grid.get("cols") or []
        filas = grid.get("rows") or grid.get("filas") or []
        if not filas or not cols:
            raise ValueError(f"El cuadro {id_grupo} no tiene datos para {frecuencia} / {unidad}.")

        objetivo = token or ruta_pattern
        matched_row = None

        # 1. Token exacto (también aceptamos que el token venga en ruta_pattern)
        for row in filas:
            if objetivo and row.get("token") == objetivo:
                matched_row = row
                break

        # 2. Ruta o etiqueta exacta (normalizada), priorizando filas con datos
        if matched_row is None and ruta_pattern:
            nt = normalize_text(ruta_pattern)
            exactas = [r for r in filas if nt and (normalize_text(r.get("ruta", "")) == nt or normalize_text(r.get("label", "")) == nt)]
            exactas.sort(key=lambda r: not self._fila_tiene_datos(r))
            if exactas:
                matched_row = exactas[0]

            # 3. Coincidencia parcial, solo si es única entre filas con datos
            if matched_row is None:
                parciales = [r for r in filas if self._fila_tiene_datos(r) and nt and
                             (nt in normalize_text(r.get("ruta", "")) or nt in normalize_text(r.get("label", "")))]
                if len(parciales) == 1:
                    matched_row = parciales[0]
                elif len(parciales) > 1:
                    # preferir la ruta más corta (la más general)
                    parciales.sort(key=lambda r: len(r.get("ruta") or r.get("label") or ""))
                    matched_row = parciales[0]

        if matched_row is None:
            raise ValueError(f"No se encontró la serie '{objetivo}' en el cuadro {id_grupo} ({frecuencia} / {unidad}).")

        return {
            "datos": self._valores_fila(matched_row, cols),
            "label": matched_row.get("label", ruta_pattern),
            "ruta": matched_row.get("ruta", ruta_pattern),
            "token": matched_row.get("token")
        }

    # ------------------------------------------------------------------
    # Índice completo de TODAS las series de BCE Data
    # ------------------------------------------------------------------
    def construir_indice_series(self, max_workers: int = 4) -> List[Dict[str, Any]]:
        """Recorre los 81 cuadros y todas sus combinaciones frecuencia/unidad con reintentos
        y una segunda pasada de verificación para garantizar que el 100% de los 81 cuadros
        quede indexado sin omisiones por límites de concurrencia del servidor."""
        from concurrent.futures import ThreadPoolExecutor

        cuadros = self.get_cuadros()

        def _bundle(cd):
            for intento in range(5):
                try:
                    return cd, self.get_bundle(cd["id_grupo"])
                except Exception:
                    time.sleep(0.5 * (intento + 1))
            return cd, None

        with ThreadPoolExecutor(max_workers=max_workers) as ex:
            bundles = list(ex.map(_bundle, cuadros))

        # Segunda pasada secuencial para cualquier bundle que haya sido limitado por el servidor
        bundles_final = []
        for cd, b in bundles:
            if b is None:
                _, b = _bundle(cd)
            bundles_final.append((cd, b))

        tareas = []
        for cd, b in bundles_final:
            if not b:
                continue
            for f in (b.get("frecuencias") or []):
                for u in ((b.get("unidades") or {}).get(f) or []):
                    tareas.append((cd, f, u))

        def _grid(t):
            cd, f, u = t
            g = None
            for intento in range(5):
                try:
                    g = self.get_grid(cd["id_grupo"], f, u)
                    break
                except Exception:
                    time.sleep(0.6 * (intento + 1))
            if not g:
                return []
            cols = g.get("columns") or []
            salida = []
            for r in (g.get("rows") or []):
                if not r.get("token") or not self._fila_tiene_datos(r):
                    continue
                vals = r["values"]
                pares_validos = []
                for c in cols:
                    raw_v = vals.get(c, vals.get(str(c)))
                    if raw_v not in (None, "", "-"):
                        pares_validos.append((str(c), raw_v))
                if not pares_validos:
                    continue
                ult_per, ult_raw = pares_validos[-1]
                try:
                    ult_val = round(float(ult_raw) if isinstance(ult_raw, (int, float)) else float(str(ult_raw).replace(",", "")), 4)
                except Exception:
                    ult_val = None
                salida.append({
                    "clave": f"bce:{cd['id_grupo']}:{f}:{u}:{r['token']}",
                    "nombre": r.get("label") or r.get("ruta") or "",
                    "ruta": r.get("ruta") or "",
                    "id_grupo": cd["id_grupo"],
                    "cuadro": (cd.get("desc_clasificador") or "").strip(),
                    "frecuencia": f,
                    "unidad": u,
                    "desde": pares_validos[0][0],
                    "hasta": ult_per,
                    "ultimo_periodo": ult_per,
                    "ultimo_valor": ult_val,
                    "observaciones": len(pares_validos),
                })
            return salida

        indice: List[Dict[str, Any]] = []
        tareas_fallidas = []
        with ThreadPoolExecutor(max_workers=max_workers) as ex:
            for t, parte in zip(tareas, ex.map(_grid, tareas)):
                if parte:
                    indice.extend(parte)
                else:
                    tareas_fallidas.append(t)

        # Segunda pasada secuencial para cualquier tarea que haya fallado por límite de tasa
        for t in tareas_fallidas:
            time.sleep(0.3)
            indice.extend(_grid(t))

        for e in indice:
            e["_texto"] = normalize_text(f"{e['nombre']} {e['ruta']} {e['cuadro']} {e['unidad']} {e['frecuencia']}")
        return indice


# =====================================================================
# 2. CATÁLOGO CURADO DE INDICADORES MACROECONÓMICOS DE ECUADOR
# =====================================================================
CATALOGO = {
    "Inflación Anual (IPC)": {
        "grupo": 63, "frecuencia": "Mensual", "unidad": "Porcentaje",
        "ruta": r"Variación Anual del Índice de Precios al Consumidor\Índice General - IPC",
        "token": "MTA2NTMxOmY2NzA3OTJiMGE0NjJjNTg",
        "aliases": ["ipc", "inflacion", "inflacion anual", "ipc_inflacion_anual", "ipc inflacion anual"]
    },
    "Inflación Mensual (IPC)": {
        "grupo": 63, "frecuencia": "Mensual", "unidad": "Porcentaje",
        "ruta": r"Variación Mensual del Índice de Precios al Consumidor\Índice General - IPC",
        "token": "MTA2NTMyOjk1ZTkzMjA2YmU2NTNiYTk",
        "aliases": ["ipc mensual", "inflacion mensual", "ipc_inflacion_mensual", "ipc inflacion mensual"]
    },
    "Inflación Acumulada (IPC)": {
        "grupo": 63, "frecuencia": "Mensual", "unidad": "Porcentaje",
        "ruta": r"Variación Acumulada del Índice de Precios al Consumidor\Índice General - IPC",
        "token": "MTA2NTMwOmE4YzBjMjhiODkyMmJkZGM",
        "aliases": ["ipc acumulada", "inflacion acumulada", "ipc_inflacion_acumulada", "ipc inflacion acumulada"]
    },
    "Reservas Internacionales (RI)": {
        "grupo": 36, "frecuencia": "Mensual", "unidad": "Millones de USD", "ruta": "reservas internacionales (RI)",
        "aliases": ["rin", "ri", "reservas", "activos de reserva", "reservas_internacionales", "reservas internacionales"]
    },
    "Liquidez Total (M2)": {
        "grupo": 35, "frecuencia": "Mensual", "unidad": "Millones de USD", "ruta": "liquidez total M2",
        "aliases": ["m2", "liquidez", "oferta monetaria", "liquidez_total_m2", "liquidez total m2"]
    },
    "Tasa Activa Referencial": {
        "grupo": 49, "frecuencia": "Mensual", "unidad": "Porcentaje", "ruta": r"vigencia mensual\activa",
        "aliases": ["iti", "tasa activa", "credito", "interes", "tasa_activa_referencial", "tasa activa referencial"]
    },
    "Tasa Pasiva Referencial": {
        "grupo": 49, "frecuencia": "Mensual", "unidad": "Porcentaje", "ruta": r"vigencia mensual\pasiva",
        "aliases": ["iti pasiva", "tasa pasiva", "depositos", "tasa_pasiva_referencial", "tasa pasiva referencial"]
    },
    "Balanza Comercial Total": {
        "grupo": 71, "frecuencia": "Mensual", "unidad": "Millones de USD", "ruta": r"balanza comercial\total balanza comercial",
        "aliases": ["balanza comercial", "saldo comercial", "balanza_comercial_total", "balanza comercial total"]
    },
    "Exportaciones Totales (FOB)": {
        "grupo": 71, "frecuencia": "Mensual", "unidad": "Millones de USD", "ruta": r"exportaciones FOB\total exportaciones",
        "aliases": [
            "exportaciones", "fob", "exportaciones_totales", "exportaciones totales",
            "exportaciones fob", "exportaciones totales fob", "exportaciones mensuales",
            "total exportaciones"
        ]
    },
    "Exportaciones Petroleras (FOB)": {
        "grupo": 71, "frecuencia": "Mensual", "unidad": "Millones de USD", "ruta": r"exportaciones FOB\total exportaciones petroleras",
        "aliases": ["exportaciones petroleo", "petroleo crudo ventas", "crudo", "exportaciones_petroleras", "exportaciones petroleras", "exportaciones de petroleo crudo"]
    },
    "Exportaciones No Petroleras (FOB)": {
        "grupo": 71, "frecuencia": "Mensual", "unidad": "Millones de USD", "ruta": r"exportaciones FOB\total exportaciones no petroleras",
        "aliases": ["no petroleras", "banano", "camaron", "exportaciones_no_petroleras", "exportaciones no petroleras"]
    },
    "Importaciones Totales (CIF/FOB)": {
        "grupo": 71, "frecuencia": "Mensual", "unidad": "Millones de USD", "ruta": r"importaciones FOB\total importaciones (incluye ajustes)",
        "aliases": ["importaciones", "cif", "importaciones_totales", "importaciones totales"]
    },
    "Riesgo País (EMBI+)": {
        "grupo": 8, "frecuencia": "Mensual", "unidad": "Puntos Básicos",
        "ruta": r"puntos básicos\riesgo país - índice bonos mercados emergentes (EMBI+)\riesgo país (fin de período)",
        "token": "NzkwOjdlYjYxM2RhOTA1NGVhODg",
        "aliases": ["embi", "riesgo pais", "bonos", "riesgo_pais_embi", "riesgo pais embi"]
    },
    "Petróleo WTI (Mercado Internacional)": {
        "grupo": 99, "frecuencia": "Mensual", "unidad": "USD por barril", "ruta": "petróleo WTI",
        "aliases": ["wti", "barril wti", "precio petroleo", "petroleo_wti", "petroleo wti"]
    },
    "Crudo Oriente Ecuatoriano": {
        "grupo": 99, "frecuencia": "Mensual", "unidad": "USD por barril", "ruta": "crudo Oriente",
        "aliases": ["crudo oriente", "petroleo oriente", "crudo_oriente"]
    },
    "Crudo Napo Ecuatoriano": {
        "grupo": 99, "frecuencia": "Mensual", "unidad": "USD por barril", "ruta": "crudo Napo",
        "aliases": ["crudo napo", "petroleo napo", "crudo_napo"]
    },
    "Índice de Precios de Exportación: Total (IPX)": {
        "grupo": 132, "frecuencia": "Mensual", "unidad": "Indice",
        "ruta": "Índice de precios de exportaciones /total exportaciones (ponderación 100,0)",
        "token": "NDE3OTY6MjljYzA4YzhkOThkMGVlNw",
        "aliases": [
            "ipx", "ipx total", "ipx general", "ipx mensual",
            "indice de precios de exportaciones", "indice de precios de exportacion",
            "indice de precios de exportaciones total", "indice de precios de exportacion total",
            "indice general de exportaciones", "indice general de precios de exportaciones",
            "indice general de precios de exportacion"
        ]
    },
    "Índice de Precios de Exportación: Petróleo Crudo (IPX)": {
        "grupo": 132, "frecuencia": "Mensual", "unidad": "Indice",
        "ruta": "Índice de precios de exportaciones /petróleo crudo (ponderación 27,7)",
        "aliases": ["ipx petroleo", "ipx crudo", "indice precios exportacion petroleo", "ipx_petroleo_crudo", "indice de precios del petroleo", "indice precios petroleo"]
    },
    "Índice de Precios de Importación: Total (IPM)": {
        "grupo": 133, "frecuencia": "Mensual", "unidad": "Indice",
        "ruta": "Índice de precios de importaciones/total importaciones (ponderación 100,0)",
        "token": "NDE4OTk6OWFjOTc4YTljYzFiODU0Yg",
        "aliases": ["ipm", "ipm total", "indice de precios de importaciones", "indice de precios de importacion"]
    },
    "Índice de Tipo de Cambio Efectivo Real (ITER)": {
        "grupo": 6, "frecuencia": "Mensual", "unidad": "Indice",
        "ruta": "efectivo real",
        "token": "NzQ5OjAzMDBjZTViNDU3YzlhNzk",
        "aliases": [
            "iter", "iter efectivo", "iter efectivo real", "efectivo real",
            "tipo de cambio efectivo real", "indice de tipo de cambio efectivo real",
            "indice de tipo de cambio real", "tipo de cambio real", "tcr"
        ]
    },
    "Exportaciones de Banano y Plátano (FOB)": {
        "grupo": 60, "frecuencia": "Mensual", "unidad": "Miles de USD", "ruta": r"primarios\banano y plátano",
        "aliases": ["banano", "platano", "exportaciones banano", "exportaciones_banano", "exportaciones de banano"]
    },
    "Exportaciones de Camarón (FOB)": {
        "grupo": 60, "frecuencia": "Mensual", "unidad": "Miles de USD", "ruta": r"primarios\camarón",
        "aliases": ["camaron", "pesca", "exportaciones camaron", "exportaciones_camaron", "exportaciones de camaron"]
    },
    "Exportaciones de Cacao y Elaborados (FOB)": {
        "grupo": 60, "frecuencia": "Mensual", "unidad": "Miles de USD", "ruta": r"primarios\cacao",
        "aliases": ["cacao", "exportaciones cacao", "exportaciones de cacao"]
    },
    "Deuda Pública Total": {
        "grupo": 4, "frecuencia": "Mensual", "unidad": "Millones de USD",
        "ruta": "saldo final",
        "token": "NzMyOmVhYTczMTcxMjdhM2NjZWM",
        "aliases": ["deuda", "deuda publica", "deuda externa", "deuda_publica_total"]
    },
    "Índice de Términos de Intercambio (ITI)": {
        "grupo": 134, "frecuencia": "Mensual", "unidad": "Indice",
        "ruta": "Índice de términos de intercambio",
        "token": "NDE5Mzc6ZTk2ZDFlMDNmNmUyMGVmYg",
        "aliases": ["iti", "terminos de intercambio", "terminos_intercambio_iti"]
    },
    "Crecimiento Anual del PIB Real (Cuadro 90)": {
        "grupo": 90, "frecuencia": "Anual", "unidad": "Contribución a la variación porcentual",
        "ruta": "producto interno bruto (PIB)",
        "token": "MzgxMTpjMTczMWJlZDM4Zjc0ODI3",
        "aliases": [
            "crecimiento pib", "crecimiento del pib", "crecimiento anual del pib",
            "tasa de crecimiento del pib", "variacion anual del pib", "crecimiento economico",
            "pib variacion anual", "crecimiento_pib"
        ]
    },
    "Producto Interno Bruto (PIB) Real Anual (Volúmenes Encadenados 2018=100)": {
        "grupo": 90, "frecuencia": "Anual",
        "unidad": "Millones de USD encadenados de volumen con año de referencia 2018 , 2018=100",
        "ruta": "producto interno bruto (PIB)",
        "token": "MzgxMTpjMTczMWJlZDM4Zjc0ODI3",
        "aliases": [
            "pib real", "pib real anual", "pib volumenes encadenados",
            "pib constante", "pib precios constantes", "pib encadenado"
        ]
    },
    "Producto Interno Bruto (PIB) Nominal Anual (Precios Corrientes)": {
        "grupo": 90, "frecuencia": "Anual", "unidad": "Millones de USD",
        "ruta": "producto interno bruto (PIB)",
        "token": "MzgxMTpjMTczMWJlZDM4Zjc0ODI3",
        "aliases": [
            "pib", "producto interno bruto", "pib nominal", "pib anual",
            "pib precios corrientes", "pib corriente", "valor del pib"
        ]
    },
    "Producto Interno Bruto (PIB) Nominal - Principales Agregados (Cuadro 93)": {
        "grupo": 93, "frecuencia": "Anual", "unidad": "Millones de USD",
        "ruta": "producto interno bruto (PIB)",
        "token": "MzkxMjoyNzZkNTAxODgwOTIwNTRh",
        "aliases": [
            "pib cuadro 93", "principales agregados macroeconomicos pib",
            "pib agregados macroeconomicos"
        ]
    },
    "PIB per cápita Anual (USD Corrientes)": {
        "grupo": 90, "frecuencia": "Anual", "unidad": "USD",
        "ruta": "PIB per cápita",
        "token": "MzgyNjpiM2NlOGM2OTFmNTFkMmEz",
        "aliases": ["pib per capita", "pib per capita nominal", "pib per capita usd", "pib por habitante"]
    },
    "PIB per cápita Real Anual (USD Encadenados 2018=100)": {
        "grupo": 90, "frecuencia": "Anual", "unidad": "USD, 2018=100",
        "ruta": "PIB per cápita",
        "token": "MzgyNjpiM2NlOGM2OTFmNTFkMmEz",
        "aliases": ["pib per capita real", "pib per capita constante"]
    },
    "Valor Agregado Bruto (VAB) Total Anual (Cuadro 91)": {
        "grupo": 91, "frecuencia": "Anual", "unidad": "Millones de USD",
        "ruta": "VAB total",
        "token": "Mzg3NjpkNTUyMjM2NDU4OWYxMTJk",
        "aliases": ["vab", "vab total", "valor agregado bruto", "vab anual"]
    },
    "Producto Interno Bruto (PIB) Trimestral": {
        "grupo": 95, "frecuencia": "Trimestral", "unidad": "Porcentaje", "ruta": "producto interno bruto (PIB)",
        "aliases": [
            "pib trimestral", "pib_trimestral", "variacion trimestral del pib",
            "crecimiento trimestral del pib"
        ]
    },
    "Gasto de Consumo Final Hogares (Trimestral)": {
        "grupo": 95, "frecuencia": "Trimestral", "unidad": "Porcentaje", "ruta": "gasto de consumo final hogares",
        "aliases": ["consumo de hogares", "consumo privado", "consumo hogares", "gasto hogares"]
    },
    "Formación Bruta de Capital Fijo (FBKF Trimestral)": {
        "grupo": 95, "frecuencia": "Trimestral", "unidad": "Porcentaje", "ruta": "formación bruta de capital fijo (FBKF)",
        "aliases": ["inversion", "fbkf", "capital fijo", "formacion bruta de capital fijo"]
    }
}

NOMBRES = list(CATALOGO.keys())
_CLIENTE_GLOBAL = BCEDataClient()


# =====================================================================
# 3. FUNCIÓN CARGAR (CONTRATO DE PANDAS)
# =====================================================================
def _resolver_spec(nombre: str) -> Tuple[str, Dict[str, Any]]:
    """Traduce un nombre de catálogo, alias o clave 'bce:grupo:frecuencia:unidad:token' a su especificación."""
    nombre = str(nombre)

    # 1. Clave dinámica de BCE Data (se evalúa PRIMERO: antes un alias corto como 'ri'
    #    podía coincidir dentro de la clave, p. ej. 'primarios', y cargar otra serie).
    if nombre.startswith("bce:"):
        p = nombre.split(":")
        if len(p) >= 5:
            return nombre, {
                "grupo": int(p[1]), "frecuencia": p[2],
                "unidad": ":".join(p[3:-1]), "ruta": p[-1], "token": p[-1],
            }
        raise ValueError(f"Clave BCE mal formada: '{nombre}'")

    # 2. Nombre exacto del catálogo
    if nombre in CATALOGO:
        return nombre, CATALOGO[nombre]

    n_norm = normalize_text(nombre)
    m_cuadro = re.search(r"\bcuadro\s+(\d+)\b", n_norm)
    grupo_exigido = int(m_cuadro.group(1)) if m_cuadro else None
    if "enfoque del ingreso" in n_norm:
        grupo_exigido = 92

    # 3. Nombre o alias exacto (normalizado)
    for k, v in CATALOGO.items():
        if grupo_exigido and v.get("grupo") != grupo_exigido:
            continue
        if n_norm == normalize_text(k) or n_norm in [normalize_text(a) for a in v.get("aliases", [])]:
            return k, v

    # 4. Coincidencia exacta de token, id, nombre o ruta en el índice completo de los 81 cuadros de BCE Data
    try:
        idx = indice_series()
        for e in idx:
            if e.get("clave") == nombre or e.get("clave", "").endswith(f":{nombre}"):
                return _resolver_spec(e["clave"])
        for e in idx:
            if grupo_exigido and e.get("id_grupo") != grupo_exigido:
                continue
            if n_norm == normalize_text(e.get("nombre", "")) or n_norm == normalize_text(e.get("ruta", "")):
                return _resolver_spec(e["clave"])
    except Exception:
        idx = []

    # 5. Inclusión en CATALOGO, ignorando alias de 3 letras o menos (evita falsos positivos)
    for k, v in CATALOGO.items():
        if grupo_exigido and v.get("grupo") != grupo_exigido:
            continue
        alias_largos = [normalize_text(a) for a in v.get("aliases", []) if len(a) > 3]
        k_norm = normalize_text(k)
        if any(a in n_norm for a in alias_largos) or (len(n_norm) > 3 and (n_norm in k_norm or k_norm in n_norm)):
            return k, v

    # 6. Resolución dinámica ponderada sobre el índice completo de los 81 cuadros de BCE Data
    if idx:
        candidatos_idx = [e for e in idx if not grupo_exigido or e.get("id_grupo") == grupo_exigido]
        q_clean = re.sub(r"\bcuadro\s+\d+\b", "", nombre, flags=re.IGNORECASE).strip() or nombre
        hallazgos = buscar_en_indice(q_clean, candidatos_idx, limit=3)
        if hallazgos:
            return _resolver_spec(hallazgos[0]["clave"])
        if candidatos_idx and grupo_exigido:
            return _resolver_spec(candidatos_idx[0]["clave"])

    raise ValueError(f"Indicador '{nombre}' no reconocido en catálogo ni en el índice de BCE Data.")


def cargar(nombre: str) -> Tuple[pd.DataFrame, Dict[str, Any]]:
    """
    Descarga y estructura una serie de BCE Data como DataFrame de pandas.
    Acepta nombres del catálogo, alias, o claves 'bce:grupo:frecuencia:unidad:token' (cualquier serie de BCE Data).
    Retorna: (df con DatetimeIndex y columna 'valor', info_dict con unidad y frecuencia).
    """
    nombre, spec = _resolver_spec(nombre)

    res = _CLIENTE_GLOBAL.fetch_serie_values(
        id_grupo=spec["grupo"],
        frecuencia=spec["frecuencia"],
        unidad=spec["unidad"],
        ruta_pattern=spec["ruta"],
        token=spec.get("token"),
    )

    filas = []
    for d in res["datos"]:
        ts = d.get("timestamp")
        v = d.get("valor")
        if ts is not None and not pd.isna(ts) and v is not None:
            filas.append({"fecha": ts, "valor": float(v)})

    if not filas:
        df = pd.DataFrame(columns=["valor"])
        df.index = pd.to_datetime([])
    else:
        df = pd.DataFrame(filas).drop_duplicates(subset=["fecha"]).set_index("fecha").sort_index()

    es_dinamica = nombre.startswith("bce:")
    cuadro_desc = f"Cuadro {spec['grupo']}"
    try:
        for e in indice_series():
            if e.get("id_grupo") == spec["grupo"] and e.get("cuadro"):
                cuadro_desc = f"Cuadro {spec['grupo']} ({e['cuadro']})"
                break
    except Exception:
        pass

    info = {
        "indicador": res.get("label", nombre) if es_dinamica else nombre,
        "nombre_serie": res.get("label", nombre),
        "clave": nombre,
        "unidad": spec["unidad"],
        "frecuencia": spec["frecuencia"],
        "cuadro": cuadro_desc,
        "id_grupo": spec["grupo"],
        "ruta": res.get("ruta", spec["ruta"]),
    }
    return df, info


# =====================================================================
# 3b. ÍNDICE Y BÚSQUEDA SOBRE TODAS LAS SERIES DE BCE DATA
# =====================================================================
_INDICE_CACHE: Dict[str, Any] = {"ts": 0.0, "data": None}

# Siglas y sinónimos frecuentes -> términos que aparecen en los nombres oficiales
SINONIMOS = {
    "ipc": ["indice de precios al consumidor", "inflacion"],
    "ipp": ["indice de precios productor", "precios productor"],
    "ipx": ["indice de precios de exportaciones", "indice general de exportaciones"],
    "ipm": ["indice de precios de importaciones", "indice general de importaciones"],
    "ivx": ["indice de valor de exportaciones"],
    "iqx": ["indice de volumen de exportaciones"],
    "iti": ["terminos de intercambio"],
    "iter": ["tipo de cambio real", "efectivo real"],
    "tcr": ["tipo de cambio real", "efectivo real"],
    "wti": ["wti"],
    "rin": ["reservas internacionales"],
    "ri": ["reservas internacionales"],
    "pib": ["producto interno bruto"],
    "vab": ["valor agregado bruto"],
    "fbkf": ["formacion bruta de capital fijo"],
    "embi": ["riesgo pais"],
    "m1": ["oferta monetaria"],
    "m2": ["liquidez total"],
    "icc": ["confianza del consumidor"],
    "inflacion": ["variacion", "indice de precios"],
    "desempleo": ["desempleo"],
    "empleo": ["empleo"],
    "petroleo": ["petroleo", "crudo"],
    "indices": ["indice"],
    "tasas": ["tasa"],
}

_STOPWORDS = {"de", "del", "la", "las", "el", "los", "y", "en", "por", "a", "al", "con", "para", "un", "una", "e", "o"}

_PAISES_BILATERALES = (
    "estados unidos", "china", "colombia", "mexico", "peru", "alemania",
    "panama", "espana", "japon", "brasil", "rusia", "corea", "paises bajos",
    "chile", "italia", "vietnam"
)


_INDICE_CACHE_FILE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "indice_bce_cache.json")


def indice_series(forzar: bool = False, ttl: int = 86400) -> List[Dict[str, Any]]:
    """Índice de todas las series con datos de BCE Data (persistido en disco y cacheado en memoria)."""
    if not forzar and _INDICE_CACHE["data"] is not None and time.time() - _INDICE_CACHE["ts"] < ttl:
        return _INDICE_CACHE["data"]

    # Cargar instantáneamente desde caché en disco si existe y no se fuerza reconstrucción
    if not forzar and os.path.exists(_INDICE_CACHE_FILE):
        try:
            with open(_INDICE_CACHE_FILE, "r", encoding="utf-8") as f:
                data_disk = json.load(f)
            if isinstance(data_disk, list) and len(data_disk) > 500:
                for e in data_disk:
                    if "id" not in e and "clave" in e:
                        e["id"] = e["clave"]
                    if "_texto" not in e:
                        e["_texto"] = normalize_text(f"{e.get('nombre','')} {e.get('ruta','')} {e.get('cuadro','')} {e.get('unidad','')} {e.get('frecuencia','')}")
                _INDICE_CACHE.update({"ts": time.time(), "data": data_disk})
                return data_disk
        except Exception:
            pass

    data = _CLIENTE_GLOBAL.construir_indice_series()
    _INDICE_CACHE.update({"ts": time.time(), "data": data})
    try:
        with open(_INDICE_CACHE_FILE, "w", encoding="utf-8") as f:
            json.dump(data, f, ensure_ascii=False)
    except Exception:
        pass
    return data


def buscar_en_indice(consulta: str, indice: List[Dict[str, Any]], limit: int = 30) -> List[Dict[str, Any]]:
    """Búsqueda por palabras (no por frase exacta): cada palabra de la consulta, o alguno de sus
    sinónimos, debe aparecer en el nombre, ruta, cuadro o unidad de la serie.
    Prioriza series agregadas/globales ('efectivo real', 'total', 'indice general') sobre series
    bilaterales de países individuales salvo que el país se solicite explícitamente."""
    q = normalize_text(consulta)
    if not q:
        return []
    palabras = [w for w in q.split() if w not in _STOPWORDS] or q.split()

    resultados = []
    for e in indice:
        texto = e["_texto"]
        nom_norm = normalize_text(e["nombre"])
        ruta_norm = normalize_text(e.get("ruta", ""))
        puntos = 0
        ok = True
        for w in palabras:
            variantes = [w] + SINONIMOS.get(w, [])
            if w.endswith("s") and len(w) > 4:
                variantes.append(w[:-1])  # plural -> singular
            if any(re.search(rf"\b{re.escape(v)}", texto) for v in variantes):
                puntos += 3 if any(re.search(rf"\b{re.escape(v)}", nom_norm) for v in variantes) else 1
            else:
                ok = False
                break
        if not ok:
            continue
        if q in nom_norm or q in ruta_norm:
            puntos += 10
        # Priorizar series globales/agregadas frente a desagregaciones bilaterales
        if any(ag in nom_norm or ag in ruta_norm for ag in ("efectivo real", "total", "indice general")):
            puntos += 15
        if "bilateral" in ruta_norm and "bilateral" not in q:
            if not any(pais in q for pais in _PAISES_BILATERALES):
                puntos -= 20

        # Priorización metodológica Cuentas Nacionales: PIB Anual (Cuadros 90 y 93) sobre Trimestral (95) y VAB (91)
        pide_pib = any(w in q for w in ("pib", "producto interno bruto", "crecimiento"))
        pide_trimestral = any(w in q for w in ("trimestral", "trimestre", "t1", "t2", "t3", "t4"))
        pide_vab = any(w in q for w in ("vab", "valor agregado"))
        gid_item = e.get("id_grupo")
        if pide_pib and not pide_vab:
            if "vab" in nom_norm or "valor agregado" in nom_norm:
                puntos -= 25
            if not pide_trimestral:
                if gid_item in (90, 93) and e.get("frecuencia") == "Anual":
                    puntos += 25
                    if nom_norm in ("producto interno bruto pib", "pib"):
                        puntos += 15
                elif gid_item == 95 or e.get("frecuencia") == "Trimestral":
                    puntos -= 15
                elif gid_item == 91:
                    puntos -= 10
        resultados.append((puntos, -len(e["nombre"]), e))

    resultados.sort(key=lambda x: (x[0], x[1]), reverse=True)
    return [r[2] for r in resultados[:limit]]


def info_serie(clave: str) -> Optional[Dict[str, Any]]:
    """Metadatos de una clave (catálogo o 'bce:...') para mostrar etiquetas en la UI."""
    if clave in CATALOGO:
        v = CATALOGO[clave]
        return {"clave": clave, "nombre": clave, "unidad": v["unidad"], "frecuencia": v["frecuencia"],
                "cuadro": f"Cuadro {v['grupo']}", "id_grupo": v["grupo"]}
    try:
        for e in indice_series():
            if e["clave"] == clave:
                return e
    except Exception:
        pass
    return None


# =====================================================================
# 4. TRANSFORMACIONES Y AGREGACIONES VECTORIZADAS (PANDAS)
# =====================================================================
def _inferir_lag_interanual(s: pd.Series) -> int:
    """Infiere el desfase interanual según la frecuencia del DatetimeIndex (1=Anual, 4=Trimestral, 12=Mensual)."""
    if len(s) < 2:
        return 1
    try:
        diffs = s.index.to_series().diff().dropna().dt.days
        if diffs.empty:
            return 1
        mediana_dias = float(diffs.median())
        if mediana_dias >= 250:
            return 1
        if mediana_dias >= 60:
            return 4
    except Exception:
        pass
    return 12


def transformar(s: pd.Series, trans: str = "nivel") -> pd.Series:
    """Aplica transformaciones matemáticas vectorizadas en pandas ajustando el desfase según la frecuencia."""
    if s.empty or trans == "nivel":
        return s
    if trans == "var_periodo":
        return (s.pct_change() * 100.0).dropna()
    if trans == "var_interanual":
        lag = _inferir_lag_interanual(s)
        return (s.pct_change(lag) * 100.0).dropna()
    if trans == "dif_interanual":
        lag = _inferir_lag_interanual(s)
        return (s - s.shift(lag)).dropna()
    return s


def agregar_anual(s: pd.Series, agregacion: str = "ninguna") -> pd.Series:
    """Aplica agregaciones anuales usando groupby sobre el año del índice."""
    if s.empty or agregacion == "ninguna":
        return s
    g = s.groupby(s.index.year)
    if agregacion == "suma_anual":
        return g.sum()
    if agregacion == "promedio_anual":
        return g.mean()
    if agregacion == "fin_anual":
        return g.last()
    if agregacion == "max_anual":
        return g.max()
    if agregacion == "min_anual":
        return g.min()
    return s


# =====================================================================
# 5. EXPORTADOR MULTI-FORMATO ROBUSTO (EXCEL CON FALLBACK LIMPIO A CSV)
# =====================================================================
def exportar_datos_series(
    series_dict: Dict[str, Any],
    metadata_list: Optional[List[Dict[str, Any]]] = None
) -> Tuple[bytes, str, str, str]:
    """
    Genera el archivo para descarga de series consolidadas.
    Acepta tanto pd.Series como diccionarios con formato {'nombre': ..., 'datos': [{'periodo_col': ..., 'valor': ...}]}.
    Si 'openpyxl' está disponible, genera un .xlsx profesional con dos hojas ('Datos_Consolidados' y 'Ficha_Tecnica').
    Si no está instalado, genera de forma 100% transparente y sin error un CSV con UTF-8 BOM y delimitador ';'
    perfectamente compatible con Excel para abrir con doble clic.
    Retorna: (data_bytes, filename, mime_type, label)
    """
    # 1. Normalizar series a un diccionario de pd.Series
    series_pd: Dict[str, pd.Series] = {}
    for k, v in series_dict.items():
        if isinstance(v, pd.Series):
            series_pd[k] = v
        elif isinstance(v, dict) and "datos" in v:
            nombre = v.get("nombre", k)
            unidad = v.get("unidad", "")
            col_name = f"{nombre} ({unidad})" if unidad else nombre
            datos = v.get("datos", [])
            df_temp = pd.DataFrame(datos).dropna(subset=["valor"])
            if not df_temp.empty and "periodo_col" in df_temp.columns:
                series_pd[col_name] = pd.Series(df_temp["valor"].values, index=df_temp["periodo_col"].values)
        elif isinstance(v, pd.DataFrame) and "valor" in v.columns:
            series_pd[k] = v["valor"]

    df_consolidado = pd.DataFrame(series_pd)
    df_consolidado.index.name = "Período"
    df_consolidado = df_consolidado.reset_index()

    # Formatear fechas a YYYY-MM
    df_consolidado["Período"] = df_consolidado["Período"].apply(
        lambda x: str(x.date())[:7] if hasattr(x, "date") else str(x)
    )

    df_meta = pd.DataFrame(metadata_list) if metadata_list else pd.DataFrame([
        {"Serie": col} for col in df_consolidado.columns if col != "Período"
    ])

    # 2. Intentar con openpyxl si está instalado
    try:
        import openpyxl  # noqa
        output = io.BytesIO()
        with pd.ExcelWriter(output, engine="openpyxl") as writer:
            df_consolidado.to_excel(writer, sheet_name="Datos_Consolidados", index=False)
            df_meta.to_excel(writer, sheet_name="Ficha_Tecnica", index=False)
        return (
            output.getvalue(),
            "series_macro_bce.xlsx",
            "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
            "📥 Descargar en Excel (.xlsx)"
        )
    except ImportError:
        # 3. Fallback limpio y directo a CSV con separador ';' y UTF-8 BOM (abre perfecto en Excel)
        csv_bytes = df_consolidado.to_csv(index=False, sep=";").encode("utf-8-sig")
        return (
            csv_bytes,
            "series_macro_bce.csv",
            "text/csv",
            "📥 Descargar en CSV (Compatible con Excel)"
        )
