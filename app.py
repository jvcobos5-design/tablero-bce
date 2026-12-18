"""
app.py - Tablero Macroeconómico BCE Data - Ecuador (Streamlit)
Conexión en vivo con la API oficial de BCE Data (https://contenido.bce.fin.ec/wp-json/bcedata/v1).

Estructura:
- Invoca directamente al módulo del agente (agent.py).
- Sin exigencia de claves de API en la interfaz web (100% amigable y transparente para el usuario final).
- Pestaña de Evolución con búsqueda avanzada de siglas/sinónimos (IPX, IPC, ITI, etc.),
  selección múltiple de series, gráfico comparativo conjunto con manejo de escalas, y descarga en Excel (.xlsx).
- Asistente conversacional IA conectado a herramientas deterministas y BCEData.
"""

import io
import os
import re
import unicodedata
from typing import Any, Dict, List, Optional, Tuple

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import streamlit as st

# Importación directa desde la capa de datos y el agente
from concurrent.futures import ThreadPoolExecutor
from datos import (
    BCEDataClient,
    CATALOGO,
    NOMBRES,
    _CLIENTE_GLOBAL,
    cargar,
    exportar_datos_series,
    normalize_text,
    transformar,
)
from agent import (
    DEFAULT_GEMINI_MODEL,
    HerramientasBCE,
    AgenteBCE,
    crear_excel_series,
    preguntar,
    parse_period_to_ym,
)

# =====================================================================
# CONFIGURACIÓN DE PÁGINA
# =====================================================================
st.set_page_config(
    page_title="EC Tablero Macroeconómico del Ecuador | BCEData",
    page_icon="🇪🇨",
    layout="wide",
    initial_sidebar_state="collapsed"
)

# =====================================================================
# INICIALIZACIÓN CON CACHÉ DE RECURSOS
# =====================================================================
@st.cache_resource
def init_app():
    c = _CLIENTE_GLOBAL
    h = HerramientasBCE(client=c)
    a = AgenteBCE(herramientas=h)
    return c, h, a

client, herramientas, agente = init_app()


@st.cache_data(ttl=21600, show_spinner=False)
def precargar_tableros_paralelo() -> bool:
    """Pre-calienta en paralelo los cuadros clave del tablero para evitar esperas secuenciales tras inactividad."""
    tareas = [
        (90, "Anual", "Contribución a la variación porcentual"),
        (36, "Mensual", "Millones de USD"),
        (35, "Mensual", "Millones de USD"),
        (49, "Mensual", "Porcentaje"),
        (71, "Mensual", "Millones de USD"),
        (71, "Mensual", "Indice"),
        (8, "Mensual", "Puntos Básicos"),
        (134, "Mensual", "Indice"),
        (132, "Mensual", "Indice"),
        (133, "Mensual", "Indice"),
        (42, "Mensual", "Millones de USD"),
    ]

    def _fetch_one(t):
        gid, frec, uni = t
        try:
            client.get_grid(gid, frecuencia=frec, unidad=uni)
        except Exception:
            pass

    with ThreadPoolExecutor(max_workers=6) as ex:
        list(ex.map(_fetch_one, tareas))
        try:
            client.get_cuadros()
        except Exception:
            pass
    return True


precargar_tableros_paralelo()


@st.cache_data(ttl=21600, show_spinner=False)
def obtener_cuadros_cached():
    return client.get_cuadros()


@st.cache_data(ttl=21600, show_spinner=False)
def obtener_bundle_cached(gid: int):
    return client.get_bundle(gid)


@st.cache_data(ttl=21600, show_spinner=False)
def obtener_grid_cached(gid: int, frec: str, uni: str):
    return client.get_grid(gid, frecuencia=frec, unidad=uni)

if "series_seleccionadas_evolucion" not in st.session_state:
    st.session_state.series_seleccionadas_evolucion = ["reservas_internacionales", "liquidez_total_m2"]

# =====================================================================
# FUNCIONES AUXILIARES DE VISUALIZACIÓN Y KPIs ESTANDARIZADOS
# =====================================================================
COLORES_PALETA = [
    "#00B4D8", "#FFB703", "#FB8500", "#2EC4B6", "#E63946",
    "#9D4EDD", "#06D6A0", "#118AB2", "#EF476F", "#FFD166"
]

MESES_CORTOS_ES = {
    1: "Ene", 2: "Feb", 3: "Mar", 4: "Abr", 5: "May", 6: "Jun",
    7: "Jul", 8: "Ago", 9: "Sep", 10: "Oct", 11: "Nov", 12: "Dic"
}

SERIES_SECTOR_EXTERNO = {
    "balanza_total": "Balanza Comercial Total",
    "balanza_petrolera": "bce:71:Mensual:Millones de USD:MzA4MzplYWQ1NzcwMzU0ZmY5MTVm",
    "balanza_no_petrolera": "bce:71:Mensual:Millones de USD:MzA4NDo1N2M0ZTc3YjM5MDI4ZTJm",
    "exp_totales": "Exportaciones Totales (FOB)",
    "exp_petroleras": "Exportaciones Petroleras (FOB)",
    "exp_no_petroleras": "Exportaciones No Petroleras (FOB)",
    "imp_totales": "Importaciones Totales (CIF/FOB)",
    "imp_petroleras": "bce:71:Mensual:Millones de USD:MzA4MDpjYzI3ZmVmYWVjNWIzZTVm",
    "imp_no_petroleras": "bce:71:Mensual:Millones de USD:MzA4MTphMTVjNDhhMWUzYTkzZTU3",
    "indice_cobertura": "bce:71:Mensual:Indice:MzA4Nzo5NTY2YTJhNzhiZjhhY2Ji",
    "iti_c71": "bce:71:Mensual:Indice:MzA4ODo1NGU1YmVjNmE1N2FhMGVj",
    "iti_c134": "Índice de Términos de Intercambio (ITI)",
    "ipx_total": "Índice de Precios de Exportación: Total (IPX)",
    "ipm_total": "Índice de Precios de Importación: Total (IPM)",
}

SERIES_LIQUIDEZ_TASAS = {
    "reservas_ri": "Reservas Internacionales (RI)",
    "liquidez_m2": "Liquidez Total (M2)",
    "oferta_m1": "bce:35:Mensual:Millones de USD:Nzk2OjZlYzIwMzEwMmFlNGJkMzY",
    "depositos_vista": "bce:35:Mensual:Millones de USD:Nzk1OjRhNGQ5NjE0NjFhZDY5NDU",
    "cuasidinero": "bce:35:Mensual:Millones de USD:Nzk3Ojc4NDY0YTE5MzZkZmU2NGQ",
    "credito_privado": "bce:42:Mensual:Millones de USD:MTg5MTo4MmI1YTZkNjY0NGZhNTNm",
    "tasa_activa": "Tasa Activa Referencial",
    "tasa_pasiva": "Tasa Pasiva Referencial",
}


def formatear_fecha_corte(periodo_str: str, es_anual: bool = False) -> str:
    """Convierte '2026-10-01' en 'Oct 2026' (o '2025' si es serie anual)."""
    if not periodo_str or periodo_str == "N/D":
        return "N/D"
    s = str(periodo_str).strip()
    m_ymd = re.match(r"^(\d{4})-(\d{2})(?:-\d{2})?$", s)
    if m_ymd:
        y, m = int(m_ymd.group(1)), int(m_ymd.group(2))
        if es_anual:
            return str(y)
        return f"{MESES_CORTOS_ES.get(m, str(m))} {y}"
    return s


def obtener_fecha_desde_horizonte(horizonte: str) -> str:
    """Traduce el selector de horizonte ('1A', '3A', '5A', 'Histórico') a YYYY-MM."""
    mapa = {"1A": "2025-01", "3A": "2023-01", "5A": "2021-01", "Histórico": "2000-01"}
    return mapa.get(horizonte, "2021-01")


def filtrar_datos_por_horizonte(datos: List[Dict[str, Any]], horizonte: str) -> List[Dict[str, Any]]:
    """Filtra una lista de observaciones [{'periodo_col', 'valor'}] según los últimos N años respecto a su propio último corte."""
    if not datos or horizonte == "Histórico":
        return datos
    anios_map = {"1A": 1, "3A": 3, "5A": 5}
    n_anios = anios_map.get(horizonte, 5)
    df = pd.DataFrame(datos).dropna(subset=["valor"])
    if df.empty:
        return datos
    fechas = pd.to_datetime(df["periodo_col"], errors="coerce")
    if fechas.isna().all():
        return datos
    max_dt = fechas.max()
    corte_min = max_dt - pd.DateOffset(years=n_anios)
    df_f = df[fechas >= corte_min]
    return df_f.to_dict("records") if not df_f.empty else datos


def calcular_kpi_coyuntura(
    id_serie: str,
    modo_delta: str = "yoy_pct",
    lag_yoy: int = 12,
    es_anual: bool = False
) -> Dict[str, Any]:
    """
    Obtiene el último valor, la fecha de corte formateada, la variación real YoY / MoM
    para la píldora de delta y los últimos 12 puntos para el sparkline de st.metric.
    """
    s_obj = herramientas.obtener_serie(id_serie, desde="2000-01")
    datos = [d for d in s_obj.get("datos", []) if d.get("valor") is not None]
    if not datos:
        return {
            "ultimo_valor": 0.0,
            "corte": "N/D",
            "delta": "Sin variación",
            "sparkline": [],
            "nombre": s_obj.get("nombre", id_serie),
            "cuadro": s_obj.get("cuadro", ""),
        }

    v_ult = float(datos[-1]["valor"])
    corte_str = formatear_fecha_corte(datos[-1]["periodo_col"], es_anual=es_anual)
    sparkline = [round(float(d["valor"]), 2) for d in datos[-12:]]

    v_prev_mom = float(datos[-2]["valor"]) if len(datos) >= 2 else None
    v_prev_yoy = float(datos[-(lag_yoy + 1)]["valor"]) if len(datos) >= (lag_yoy + 1) else None

    delta_txt = "0.0%"
    if modo_delta == "yoy_pct":
        partes = []
        if v_prev_yoy is not None and v_prev_yoy != 0:
            yoy = ((v_ult - v_prev_yoy) / abs(v_prev_yoy)) * 100.0
            partes.append(f"{yoy:+.1f}% YoY")
        if v_prev_mom is not None and v_prev_mom != 0:
            mom = ((v_ult - v_prev_mom) / abs(v_prev_mom)) * 100.0
            partes.append(f"{mom:+.1f}% MoM")
        delta_txt = "  |  ".join(partes) if partes else "0.0% YoY"
    elif modo_delta == "yoy_pp":
        partes = []
        if v_prev_yoy is not None:
            yoy_pp = v_ult - v_prev_yoy
            partes.append(f"{yoy_pp:+.2f} p.p. YoY")
        if not es_anual and v_prev_mom is not None:
            mom_pp = v_ult - v_prev_mom
            partes.append(f"{mom_pp:+.2f} p.p. MoM")
        delta_txt = "  |  ".join(partes) if partes else "0.00 p.p."
    elif modo_delta == "yoy_pts":
        partes = []
        if v_prev_yoy is not None:
            yoy_pts = v_ult - v_prev_yoy
            partes.append(f"{yoy_pts:+,.0f} pts YoY")
        if v_prev_mom is not None:
            mom_pts = v_ult - v_prev_mom
            partes.append(f"{mom_pts:+,.0f} pts MoM")
        delta_txt = "  |  ".join(partes) if partes else "0 pts"
    elif modo_delta == "saldo_usd":
        partes = []
        if v_prev_yoy is not None and v_prev_yoy != 0:
            yoy_pct = ((v_ult - v_prev_yoy) / abs(v_prev_yoy)) * 100.0
            partes.append(f"{yoy_pct:+.1f}% YoY")
        if v_prev_mom is not None:
            mom_usd = v_ult - v_prev_mom
            partes.append(f"{mom_usd:+,.1f} M MoM")
        delta_txt = "  |  ".join(partes) if partes else "0.0% YoY"

    return {
        "ultimo_valor": v_ult,
        "corte": corte_str,
        "delta": delta_txt,
        "sparkline": sparkline,
        "nombre": s_obj.get("nombre", id_serie),
        "cuadro": s_obj.get("cuadro", ""),
    }


def render_tarjeta_kpi(
    col: Any,
    titulo: str,
    valor_fmt: str,
    kpi_data: Dict[str, Any],
    delta_color: str = "normal",
    nota_extra: str = ""
) -> None:
    """Renderiza una tarjeta st.metric con sparkline de 12 períodos, delta YoY/MoM real y fecha de corte discreta."""
    corte = kpi_data.get("corte", "N/D")
    etiqueta = f"{titulo}  ·  Corte: {corte}"
    spark = kpi_data.get("sparkline", [])
    ayuda = f"{kpi_data.get('nombre', titulo)} ({kpi_data.get('cuadro', 'BCEData')}) — Último corte oficial: {corte}."
    if nota_extra:
        ayuda += f" {nota_extra}"
    try:
        col.metric(
            label=etiqueta,
            value=valor_fmt,
            delta=kpi_data.get("delta"),
            delta_color=delta_color,
            help=ayuda,
            border=True,
            chart_data=spark if len(spark) >= 2 else None,
            chart_type="area",
        )
    except TypeError:
        col.metric(
            label=etiqueta,
            value=valor_fmt,
            delta=kpi_data.get("delta"),
            delta_color=delta_color,
            help=ayuda,
        )


def crear_grafico_lineas(datos: List[Dict[str, Any]], titulo: str, unidad: str, color: str = "#00B4D8") -> go.Figure:
    df = pd.DataFrame(datos).dropna(subset=["valor"])
    if df.empty:
        fig = go.Figure()
        fig.add_annotation(text="Sin datos disponibles en este rango", showarrow=False)
        return fig

    fig = go.Figure(go.Scatter(
        x=df["periodo_col"], y=df["valor"], mode="lines+markers",
        line=dict(color=color, width=2.5), marker=dict(size=4), name=titulo,
        hovertemplate=f"<b>%{{x}}</b>: %{{y:,.2f}} {unidad}<extra></extra>"
    ))
    fig.update_layout(
        title=titulo, xaxis_title="Período", yaxis_title=unidad,
        hovermode="x unified", template="plotly_dark", margin=dict(l=40, r=40, t=50, b=40)
    )
    return fig


def crear_grafico_balanza_comercial(
    datos_bal: List[Dict[str, Any]],
    datos_exp: List[Dict[str, Any]],
    datos_imp: List[Dict[str, Any]],
    titulo: str = "Balanza Comercial Mensual: Exportaciones, Importaciones y Saldo (Millones USD)"
) -> go.Figure:
    """Gráfico combinado de barras (Saldo Comercial) + líneas (Exportaciones FOB e Importaciones Totales)."""
    df_b = pd.DataFrame(datos_bal).dropna(subset=["valor"])
    df_x = pd.DataFrame(datos_exp).dropna(subset=["valor"])
    df_m = pd.DataFrame(datos_imp).dropna(subset=["valor"])

    fig = go.Figure()
    if not df_b.empty:
        colores_barras = ["#06D6A0" if v >= 0 else "#EF476F" for v in df_b["valor"]]
        fig.add_trace(go.Bar(
            x=df_b["periodo_col"],
            y=df_b["valor"],
            name="Saldo Balanza Comercial",
            marker_color=colores_barras,
            opacity=0.75,
            hovertemplate="<b>Saldo (%{x})</b>: $%{y:,.1f} M<extra></extra>"
        ))
    if not df_x.empty:
        fig.add_trace(go.Scatter(
            x=df_x["periodo_col"],
            y=df_x["valor"],
            mode="lines+markers",
            name="Exportaciones Totales (FOB)",
            line=dict(color="#00B4D8", width=2.4),
            marker=dict(size=4),
            hovertemplate="<b>Exportaciones (%{x})</b>: $%{y:,.1f} M<extra></extra>"
        ))
    if not df_m.empty:
        fig.add_trace(go.Scatter(
            x=df_m["periodo_col"],
            y=df_m["valor"],
            mode="lines+markers",
            name="Importaciones Totales",
            line=dict(color="#FFB703", width=2.4),
            marker=dict(size=4),
            hovertemplate="<b>Importaciones (%{x})</b>: $%{y:,.1f} M<extra></extra>"
        ))

    fig.update_layout(
        title=titulo,
        xaxis_title="Período",
        yaxis_title="Millones de USD",
        hovermode="x unified",
        template="plotly_dark",
        barmode="relative",
        margin=dict(l=40, r=40, t=55, b=40),
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1)
    )
    return fig


def crear_grafico_comparativo_multi(
    series_dict: Dict[str, Dict[str, Any]],
    titulo: str,
    modo_escala: str = "auto"
) -> go.Figure:
    """
    Construye un gráfico conjunto para múltiples series con manejo inteligente de escalas:
    - 'auto' / 'original': si difieren las unidades, usa eje secundario (hasta 2 unidades) o gráfico normal.
    - 'secundario': fuerza el uso de un eje Y secundario para la segunda unidad.
    - 'base100': normaliza cada serie dividiendo por su primer valor válido (* 100).
    """
    series_validas = {sid: s for sid, s in series_dict.items() if s.get("datos")}
    if not series_validas:
        fig = go.Figure()
        fig.add_annotation(text="Seleccione al menos una serie para visualizar", showarrow=False)
        return fig

    unidades_distintas = list({s.get("unidad", "") for s in series_validas.values()})

    usar_secundario = (modo_escala == "secundario") or (modo_escala == "auto" and len(unidades_distintas) == 2)
    es_base100 = (modo_escala == "base100")

    if usar_secundario and not es_base100:
        fig = make_subplots(specs=[[{"secondary_y": True}]])
    else:
        fig = go.Figure()

    u_primera = unidades_distintas[0] if unidades_distintas else ""

    for i, (sid, s_obj) in enumerate(series_validas.items()):
        nombre = s_obj.get("nombre", sid)
        unidad = s_obj.get("unidad", "")
        datos = s_obj.get("datos", [])
        df = pd.DataFrame(datos).dropna(subset=["valor"])
        if df.empty:
            continue

        color = COLORES_PALETA[i % len(COLORES_PALETA)]

        if es_base100:
            v_ini = df["valor"].iloc[0]
            if v_ini != 0:
                y_vals = (df["valor"] / abs(v_ini)) * 100.0
            else:
                y_vals = df["valor"]
            h_temp = f"<b>{nombre}</b>: %{{y:,.1f}} pts (Base 100)<extra></extra>"
            fig.add_trace(go.Scatter(
                x=df["periodo_col"], y=y_vals, mode="lines+markers",
                line=dict(width=2.5, color=color), marker=dict(size=4), name=f"{nombre} (Base 100)",
                hovertemplate=h_temp
            ))
        elif usar_secundario:
            sec_axis = (unidad != u_primera)
            h_temp = f"<b>{nombre}</b>: %{{y:,.2f}} {unidad}<extra></extra>"
            fig.add_trace(go.Scatter(
                x=df["periodo_col"], y=df["valor"], mode="lines+markers",
                line=dict(width=2.5, color=color), marker=dict(size=4), name=f"{nombre} ({unidad})",
                hovertemplate=h_temp
            ), secondary_y=sec_axis)
        else:
            h_temp = f"<b>{nombre}</b>: %{{y:,.2f}} {unidad}<extra></extra>"
            fig.add_trace(go.Scatter(
                x=df["periodo_col"], y=df["valor"], mode="lines+markers",
                line=dict(width=2.5, color=color), marker=dict(size=4), name=f"{nombre} ({unidad})",
                hovertemplate=h_temp
            ))

    layout_args = dict(
        title=titulo, xaxis_title="Período",
        hovermode="x unified", template="plotly_dark",
        margin=dict(l=40, r=40, t=55, b=40),
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1)
    )

    if es_base100:
        layout_args["yaxis_title"] = "Índice Base 100"
    elif usar_secundario:
        fig.update_yaxes(title_text=u_primera, secondary_y=False)
        if len(unidades_distintas) > 1:
            fig.update_yaxes(title_text=unidades_distintas[1], secondary_y=True)
    elif len(unidades_distintas) == 1:
        layout_args["yaxis_title"] = u_primera

    fig.update_layout(**layout_args)
    return fig


# =====================================================================
# CABECERA SUPERIOR COMPACTA (SIN BARRA LATERAL)
# =====================================================================
col_hdr_titulo, col_hdr_horizonte, col_hdr_refresh, col_hdr_fuente = st.columns(
    [4.4, 2.5, 1.1, 1.0], vertical_alignment="center"
)

with col_hdr_titulo:
    st.markdown("## 🇪🇨 EC Tablero Macroeconómico del Ecuador")
    st.caption("Monitoreo de liquidez, sector externo, riesgo soberano y asistente IA conectado en vivo a **BCE Data**.")

with col_hdr_horizonte:
    if hasattr(st, "segmented_control"):
        horizonte_activo = st.segmented_control(
            "Horizonte temporal",
            options=["1A", "3A", "5A", "Histórico"],
            default="5A",
            label_visibility="collapsed",
            key="ctrl_horizonte_top"
        ) or "5A"
    else:
        horizonte_activo = st.radio(
            "Horizonte temporal",
            options=["1A", "3A", "5A", "Histórico"],
            index=2,
            horizontal=True,
            label_visibility="collapsed",
            key="ctrl_horizonte_top"
        )

with col_hdr_refresh:
    if st.button("🔄 Actualizar", use_container_width=True, key="btn_actualizar_top"):
        client.clear_cache()
        st.cache_data.clear()
        st.toast("Caché limpiada y datos re-sincronizados con BCE Data.", icon="🔄")
        st.rerun()

with col_hdr_fuente:
    with st.popover("ℹ️ Fuente", use_container_width=True):
        st.markdown(
            "### 🏛️ Fuente Oficial: BCE Data\n"
            "- **API REST:** `contenido.bce.fin.ec/wp-json/bcedata/v1`\n"
            "- **Moneda:** USD (Economía dolarizada del Ecuador).\n"
            "- **Enfoque Dolarización:** Prioriza liquidez agregada (M2), reservas internacionales (RI), balanza comercial (petrolera y no petrolera), tasas de interés y riesgo soberano (EMBI+).\n"
            "- **Cálculo Determinista:** Todas las variaciones, saldos, spreads y estadísticas se computan en Python (`pandas`), garantizando cero alucinaciones."
        )

fecha_desde = obtener_fecha_desde_horizonte(horizonte_activo)

# =====================================================================
# PESTAÑAS PRINCIPALES
# =====================================================================
tab_panorama, tab_externo, tab_liquidez, tab_evolucion, tab_agente, tab_explorar = st.tabs([
    "📊 Panorama",
    "🚢 Sector Externo",
    "🏦 Liquidez & Tasas",
    "🔍 Evolución",
    "💬 Agente IA",
    "🔎 Explorar BCE Data"
])

# ─── PESTAÑA 1: PANORAMA ─────────────────────────────────────────────
with tab_panorama:
    st.subheader("Coyuntura de la Economía Dolarizada")
    st.caption("Indicadores clave con variación interanual (YoY) y mensual (MoM) real y tendencia de los últimos 12 períodos.")
    c1, c2, c3 = st.columns(3)
    c4, c5, c6 = st.columns(3)

    # 1. PIB Real (Variación Anual - Cuadro 90) — Reemplaza a Inflación Anual
    try:
        kpi_pib = calcular_kpi_coyuntura("Crecimiento Anual del PIB Real (Cuadro 90)", modo_delta="yoy_pp", lag_yoy=1, es_anual=True)
        render_tarjeta_kpi(c1, "PIB Real (Var. Anual)", f"{kpi_pib['ultimo_valor']:+.2f}%", kpi_pib)
    except Exception as e:
        c1.error(f"Error PIB Real: {e}")

    # 2. Reservas Internacionales (RI - Cuadro 36)
    try:
        kpi_rin = calcular_kpi_coyuntura("reservas_internacionales", modo_delta="yoy_pct", lag_yoy=12)
        render_tarjeta_kpi(c2, "Reservas Internacionales (RI)", f"${kpi_rin['ultimo_valor']:,.1f} M", kpi_rin)
    except Exception as e:
        c2.error(f"Error RI: {e}")

    # 3. Liquidez Total (M2 - Cuadro 35)
    try:
        kpi_m2 = calcular_kpi_coyuntura("liquidez_total_m2", modo_delta="yoy_pct", lag_yoy=12)
        render_tarjeta_kpi(c3, "Liquidez Total (M2)", f"${kpi_m2['ultimo_valor']:,.1f} M", kpi_m2)
    except Exception as e:
        c3.error(f"Error M2: {e}")

    # 4. Tasa Activa Referencial (Cuadro 49)
    try:
        kpi_tas = calcular_kpi_coyuntura("tasa_activa_referencial", modo_delta="yoy_pp", lag_yoy=12)
        render_tarjeta_kpi(c4, "Tasa Activa Referencial", f"{kpi_tas['ultimo_valor']:.2f}%", kpi_tas)
    except Exception as e:
        c4.error(f"Error Tasa Activa: {e}")

    # 5. Balanza Comercial Total (Cuadro 71)
    try:
        kpi_bal = calcular_kpi_coyuntura("balanza_comercial_total", modo_delta="saldo_usd", lag_yoy=12)
        render_tarjeta_kpi(c5, "Balanza Comercial Total", f"${kpi_bal['ultimo_valor']:+,.1f} M", kpi_bal)
    except Exception as e:
        c5.error(f"Error Balanza: {e}")

    # 6. Riesgo País (EMBI+ - Cuadro 8)
    try:
        kpi_emb = calcular_kpi_coyuntura("riesgo_pais_embi", modo_delta="yoy_pts", lag_yoy=12)
        render_tarjeta_kpi(c6, "Riesgo País (EMBI+)", f"{kpi_emb['ultimo_valor']:,.0f} pts", kpi_emb, delta_color="inverse")
    except Exception as e:
        c6.error(f"Error EMBI+: {e}")

    st.markdown("---")
    col_g_hdr1, col_g_hdr2 = st.columns([2, 2], vertical_alignment="center")
    with col_g_hdr1:
        st.subheader(f"Dinámica Macroeconómica ({horizonte_activo})")
    with col_g_hdr2:
        if hasattr(st, "segmented_control"):
            vista_izq_panorama = st.segmented_control(
                "Gráfico izquierdo",
                options=["🚢 Balanza Comercial Mensual", "📉 Riesgo País (EMBI+)"],
                default="🚢 Balanza Comercial Mensual",
                label_visibility="collapsed",
                key="sel_grafico_izq_panorama"
            ) or "🚢 Balanza Comercial Mensual"
        else:
            vista_izq_panorama = st.radio(
                "Gráfico izquierdo",
                options=["🚢 Balanza Comercial Mensual", "📉 Riesgo País (EMBI+)"],
                index=0,
                horizontal=True,
                label_visibility="collapsed",
                key="sel_grafico_izq_panorama"
            )

    p_col1, p_col2 = st.columns(2)
    try:
        if "Balanza" in vista_izq_panorama:
            s_bal_p = herramientas.obtener_serie(SERIES_SECTOR_EXTERNO["balanza_total"], desde="2000-01")
            s_exp_p = herramientas.obtener_serie(SERIES_SECTOR_EXTERNO["exp_totales"], desde="2000-01")
            s_imp_p = herramientas.obtener_serie(SERIES_SECTOR_EXTERNO["imp_totales"], desde="2000-01")
            fig_izq = crear_grafico_balanza_comercial(
                filtrar_datos_por_horizonte(s_bal_p["datos"], horizonte_activo),
                filtrar_datos_por_horizonte(s_exp_p["datos"], horizonte_activo),
                filtrar_datos_por_horizonte(s_imp_p["datos"], horizonte_activo),
                titulo=f"Balanza Comercial Mensual: Exportaciones, Importaciones y Saldo ({horizonte_activo})"
            )
            p_col1.plotly_chart(fig_izq, use_container_width=True, key="chart_pan_izq_bal")
        else:
            s_emb_p = herramientas.obtener_serie("riesgo_pais_embi", desde="2000-01")
            fig_izq = crear_grafico_lineas(
                filtrar_datos_por_horizonte(s_emb_p["datos"], horizonte_activo),
                f"Riesgo País EMBI+ (Puntos Básicos — {horizonte_activo})",
                "pts",
                color="#EF476F"
            )
            p_col1.plotly_chart(fig_izq, use_container_width=True, key="chart_pan_izq_embi")
    except Exception as e:
        p_col1.error(f"Error generando gráfico izquierdo: {e}")

    try:
        s_rin_p = herramientas.obtener_serie("reservas_internacionales", desde="2000-01")
        fig_rin = crear_grafico_lineas(
            filtrar_datos_por_horizonte(s_rin_p["datos"], horizonte_activo),
            f"Reservas Internacionales (Millones USD — {horizonte_activo})",
            "M USD",
            color="#2EC4B6"
        )
        p_col2.plotly_chart(fig_rin, use_container_width=True, key="chart_pan_rin")
    except Exception as e:
        p_col2.error(f"Error generando gráfico de reservas: {e}")

# ─── PESTAÑA 2: SECTOR EXTERNO ───────────────────────────────────────
with tab_externo:
    st.subheader("🚢 Sector Externo: Balanza Comercial e Índices de Comercio Exterior")
    st.caption("Seguimiento mensual de flujos comerciales (Cuadro 71) y términos de intercambio (Cuadros 132–134) que determinan la entrada de divisas a la economía dolarizada.")

    try:
        se1, se2, se3, se4 = st.columns(4)
        k_btot = calcular_kpi_coyuntura(SERIES_SECTOR_EXTERNO["balanza_total"], modo_delta="saldo_usd", lag_yoy=12)
        k_bpet = calcular_kpi_coyuntura(SERIES_SECTOR_EXTERNO["balanza_petrolera"], modo_delta="saldo_usd", lag_yoy=12)
        k_bnop = calcular_kpi_coyuntura(SERIES_SECTOR_EXTERNO["balanza_no_petrolera"], modo_delta="saldo_usd", lag_yoy=12)
        k_iti = calcular_kpi_coyuntura(SERIES_SECTOR_EXTERNO["iti_c134"], modo_delta="yoy_pct", lag_yoy=12)

        render_tarjeta_kpi(se1, "Balanza Total", f"${k_btot['ultimo_valor']:+,.1f} M", k_btot)
        render_tarjeta_kpi(se2, "Balanza Petrolera", f"${k_bpet['ultimo_valor']:+,.1f} M", k_bpet)
        render_tarjeta_kpi(se3, "Balanza No Petrolera", f"${k_bnop['ultimo_valor']:+,.1f} M", k_bnop)
        render_tarjeta_kpi(se4, "Términos Intercambio (ITI)", f"{k_iti['ultimo_valor']:,.1f} pts", k_iti)

        s_btot = herramientas.obtener_serie(SERIES_SECTOR_EXTERNO["balanza_total"], desde="2000-01")
        s_bpet = herramientas.obtener_serie(SERIES_SECTOR_EXTERNO["balanza_petrolera"], desde="2000-01")
        s_bnop = herramientas.obtener_serie(SERIES_SECTOR_EXTERNO["balanza_no_petrolera"], desde="2000-01")

        s_xtot = herramientas.obtener_serie(SERIES_SECTOR_EXTERNO["exp_totales"], desde="2000-01")
        s_xpet = herramientas.obtener_serie(SERIES_SECTOR_EXTERNO["exp_petroleras"], desde="2000-01")
        s_xnop = herramientas.obtener_serie(SERIES_SECTOR_EXTERNO["exp_no_petroleras"], desde="2000-01")
        s_mtot = herramientas.obtener_serie(SERIES_SECTOR_EXTERNO["imp_totales"], desde="2000-01")

        col_se_g1, col_se_g2 = st.columns(2)

        # Gráfico 1: Desglose de Balanza Comercial (Petrolera, No Petrolera y Total)
        df_bpet = pd.DataFrame(filtrar_datos_por_horizonte(s_bpet["datos"], horizonte_activo)).dropna(subset=["valor"])
        df_bnop = pd.DataFrame(filtrar_datos_por_horizonte(s_bnop["datos"], horizonte_activo)).dropna(subset=["valor"])
        df_btot = pd.DataFrame(filtrar_datos_por_horizonte(s_btot["datos"], horizonte_activo)).dropna(subset=["valor"])

        fig_desglose_bal = go.Figure()
        if not df_bpet.empty:
            fig_desglose_bal.add_trace(go.Bar(
                x=df_bpet["periodo_col"], y=df_bpet["valor"],
                name="Saldo Petrolero", marker_color="#00B4D8", opacity=0.82
            ))
        if not df_bnop.empty:
            fig_desglose_bal.add_trace(go.Bar(
                x=df_bnop["periodo_col"], y=df_bnop["valor"],
                name="Saldo No Petrolero", marker_color="#FB8500", opacity=0.82
            ))
        if not df_btot.empty:
            fig_desglose_bal.add_trace(go.Scatter(
                x=df_btot["periodo_col"], y=df_btot["valor"],
                mode="lines+markers", name="Balanza Comercial Total",
                line=dict(color="#06D6A0", width=2.8), marker=dict(size=5)
            ))
        fig_desglose_bal.update_layout(
            title=f"Balanza Comercial: Total, Petrolera y No Petrolera ({horizonte_activo})",
            xaxis_title="Período", yaxis_title="Millones de USD",
            barmode="relative", hovermode="x unified", template="plotly_dark",
            margin=dict(l=40, r=40, t=55, b=40),
            legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1)
        )
        col_se_g1.plotly_chart(fig_desglose_bal, use_container_width=True, key="chart_se_balanzas")

        # Gráfico 2: Exportaciones (Totales, Petroleras, No Petroleras) vs. Importaciones Totales
        fig_flujos_ext = crear_grafico_comparativo_multi({
            "exp_tot": {**s_xtot, "nombre": "Exportaciones Totales (FOB)", "datos": filtrar_datos_por_horizonte(s_xtot["datos"], horizonte_activo)},
            "imp_tot": {**s_mtot, "nombre": "Importaciones Totales", "datos": filtrar_datos_por_horizonte(s_mtot["datos"], horizonte_activo)},
            "exp_nop": {**s_xnop, "nombre": "Exportaciones No Petroleras", "datos": filtrar_datos_por_horizonte(s_xnop["datos"], horizonte_activo)},
            "exp_pet": {**s_xpet, "nombre": "Exportaciones Petroleras", "datos": filtrar_datos_por_horizonte(s_xpet["datos"], horizonte_activo)},
        }, f"Exportaciones vs. Importaciones Mensuales ({horizonte_activo})", modo_escala="original")
        col_se_g2.plotly_chart(fig_flujos_ext, use_container_width=True, key="chart_se_exp_imp")

        # Gráfico 3: Índices de Comercio Exterior (Cobertura, Términos de Intercambio ITI, IPX e IPM)
        s_cob = herramientas.obtener_serie(SERIES_SECTOR_EXTERNO["indice_cobertura"], desde="2000-01")
        s_iti = herramientas.obtener_serie(SERIES_SECTOR_EXTERNO["iti_c134"], desde="2000-01")
        s_ipx = herramientas.obtener_serie(SERIES_SECTOR_EXTERNO["ipx_total"], desde="2000-01")
        s_ipm = herramientas.obtener_serie(SERIES_SECTOR_EXTERNO["ipm_total"], desde="2000-01")

        fig_indices_ext = crear_grafico_comparativo_multi({
            "cob": {**s_cob, "nombre": "Índice de Cobertura (Cuadro 71)", "datos": filtrar_datos_por_horizonte(s_cob["datos"], horizonte_activo)},
            "iti": {**s_iti, "nombre": "Términos de Intercambio (ITI - Cuadro 134)", "datos": filtrar_datos_por_horizonte(s_iti["datos"], horizonte_activo)},
            "ipx": {**s_ipx, "nombre": "Índice Precios Exportación (IPX Total)", "datos": filtrar_datos_por_horizonte(s_ipx["datos"], horizonte_activo)},
            "ipm": {**s_ipm, "nombre": "Índice Precios Importación (IPM Total)", "datos": filtrar_datos_por_horizonte(s_ipm["datos"], horizonte_activo)},
        }, f"Índices de Comercio Exterior: Cobertura, Términos de Intercambio (ITI), IPX e IPM ({horizonte_activo})", modo_escala="original")
        st.plotly_chart(fig_indices_ext, use_container_width=True, key="chart_se_indices")
    except Exception as e:
        st.error(f"Error cargando módulo de Sector Externo: {e}")

# ─── PESTAÑA 3: LIQUIDEZ & TASAS ─────────────────────────────────────
with tab_liquidez:
    st.subheader("🏦 Liquidez, Agregados Monetarios, Crédito y Tasas de Interés")
    st.caption("Monitoreo de Reservas Internacionales (RI), Liquidez Total (M2), Depósitos/Crédito y Tasas de Interés Activa, Pasiva y su Spread.")

    try:
        lt1, lt2, lt3, lt4 = st.columns(4)
        k_ri_l = calcular_kpi_coyuntura(SERIES_LIQUIDEZ_TASAS["reservas_ri"], modo_delta="yoy_pct", lag_yoy=12)
        k_m2_l = calcular_kpi_coyuntura(SERIES_LIQUIDEZ_TASAS["liquidez_m2"], modo_delta="yoy_pct", lag_yoy=12)
        k_cr_l = calcular_kpi_coyuntura(SERIES_LIQUIDEZ_TASAS["credito_privado"], modo_delta="yoy_pct", lag_yoy=12)
        k_ta_l = calcular_kpi_coyuntura(SERIES_LIQUIDEZ_TASAS["tasa_activa"], modo_delta="yoy_pp", lag_yoy=12)
        k_tp_l = calcular_kpi_coyuntura(SERIES_LIQUIDEZ_TASAS["tasa_pasiva"], modo_delta="yoy_pp", lag_yoy=12)

        s_ta = herramientas.obtener_serie(SERIES_LIQUIDEZ_TASAS["tasa_activa"], desde="2000-01")
        s_tp = herramientas.obtener_serie(SERIES_LIQUIDEZ_TASAS["tasa_pasiva"], desde="2000-01")
        df_ta = pd.DataFrame(s_ta["datos"]).dropna(subset=["valor"]).rename(columns={"valor": "activa"})
        df_tp = pd.DataFrame(s_tp["datos"]).dropna(subset=["valor"]).rename(columns={"valor": "pasiva"})
        df_sp = pd.merge(df_ta[["periodo_col", "activa"]], df_tp[["periodo_col", "pasiva"]], on="periodo_col")
        df_sp["spread"] = df_sp["activa"] - df_sp["pasiva"]
        datos_spread = [{"periodo_col": r["periodo_col"], "valor": round(float(r["spread"]), 2)} for _, r in df_sp.iterrows()]

        spread_ult = float(df_sp["spread"].iloc[-1]) if not df_sp.empty else 0.0
        spread_yoy = spread_ult - float(df_sp["spread"].iloc[-13]) if len(df_sp) >= 13 else 0.0
        spread_mom = spread_ult - float(df_sp["spread"].iloc[-2]) if len(df_sp) >= 2 else 0.0
        kpi_spread = {
            "ultimo_valor": spread_ult,
            "corte": k_ta_l["corte"],
            "delta": f"{spread_yoy:+.2f} p.p. YoY  |  {spread_mom:+.2f} p.p. MoM",
            "sparkline": [round(float(v), 2) for v in df_sp["spread"].tail(12).tolist()],
            "nombre": "Spread Tasa Activa - Tasa Pasiva Referencial",
            "cuadro": "Cuadro 49 (BCEData)",
        }

        render_tarjeta_kpi(lt1, "Reservas Internacionales (RI)", f"${k_ri_l['ultimo_valor']:,.1f} M", k_ri_l)
        render_tarjeta_kpi(lt2, "Liquidez Total (M2)", f"${k_m2_l['ultimo_valor']:,.1f} M", k_m2_l)
        render_tarjeta_kpi(lt3, "Crédito al Sector Privado", f"${k_cr_l['ultimo_valor']:,.1f} M", k_cr_l)
        render_tarjeta_kpi(
            lt4,
            "Spread Financiero (Activa - Pasiva)",
            f"{spread_ult:.2f} p.p.",
            kpi_spread,
            nota_extra=f"Activa: {k_ta_l['ultimo_valor']:.2f}% | Pasiva: {k_tp_l['ultimo_valor']:.2f}%"
        )

        s_ri = herramientas.obtener_serie(SERIES_LIQUIDEZ_TASAS["reservas_ri"], desde="2000-01")
        s_m2 = herramientas.obtener_serie(SERIES_LIQUIDEZ_TASAS["liquidez_m2"], desde="2000-01")
        s_m1 = herramientas.obtener_serie(SERIES_LIQUIDEZ_TASAS["oferta_m1"], desde="2000-01")
        s_dep_v = herramientas.obtener_serie(SERIES_LIQUIDEZ_TASAS["depositos_vista"], desde="2000-01")
        s_cuasi = herramientas.obtener_serie(SERIES_LIQUIDEZ_TASAS["cuasidinero"], desde="2000-01")
        s_cred = herramientas.obtener_serie(SERIES_LIQUIDEZ_TASAS["credito_privado"], desde="2000-01")

        col_lt_g1, col_lt_g2 = st.columns(2)

        # Gráfico 1: Liquidez Total (M2), Oferta Monetaria (M1) y Reservas Internacionales (RI)
        fig_liquidez = crear_grafico_comparativo_multi({
            "m2": {**s_m2, "nombre": "Liquidez Total (M2)", "datos": filtrar_datos_por_horizonte(s_m2["datos"], horizonte_activo)},
            "m1": {**s_m1, "nombre": "Oferta Monetaria (M1)", "datos": filtrar_datos_por_horizonte(s_m1["datos"], horizonte_activo)},
            "ri": {**s_ri, "nombre": "Reservas Internacionales (RI)", "datos": filtrar_datos_por_horizonte(s_ri["datos"], horizonte_activo)},
        }, f"Liquidez Total (M2), Oferta Monetaria (M1) y Reservas (RI) ({horizonte_activo})", modo_escala="secundario")
        col_lt_g1.plotly_chart(fig_liquidez, use_container_width=True, key="chart_lt_m2_ri")

        # Gráfico 2: Tasa Activa, Tasa Pasiva y Spread Financiero
        df_ta_h = pd.DataFrame(filtrar_datos_por_horizonte(s_ta["datos"], horizonte_activo)).dropna(subset=["valor"])
        df_tp_h = pd.DataFrame(filtrar_datos_por_horizonte(s_tp["datos"], horizonte_activo)).dropna(subset=["valor"])
        df_sp_h = pd.DataFrame(filtrar_datos_por_horizonte(datos_spread, horizonte_activo)).dropna(subset=["valor"])

        fig_tasas = go.Figure()
        if not df_sp_h.empty:
            fig_tasas.add_trace(go.Bar(
                x=df_sp_h["periodo_col"], y=df_sp_h["valor"],
                name="Spread (Activa - Pasiva, p.p.)", marker_color="#9D4EDD", opacity=0.45,
                hovertemplate="<b>Spread (%{x})</b>: %{y:.2f} p.p.<extra></extra>"
            ))
        if not df_ta_h.empty:
            fig_tasas.add_trace(go.Scatter(
                x=df_ta_h["periodo_col"], y=df_ta_h["valor"],
                mode="lines+markers", name="Tasa Activa Referencial (%)",
                line=dict(color="#FFB703", width=2.6), marker=dict(size=4)
            ))
        if not df_tp_h.empty:
            fig_tasas.add_trace(go.Scatter(
                x=df_tp_h["periodo_col"], y=df_tp_h["valor"],
                mode="lines+markers", name="Tasa Pasiva Referencial (%)",
                line=dict(color="#00B4D8", width=2.6), marker=dict(size=4)
            ))
        fig_tasas.update_layout(
            title=f"Tasas de Interés Referenciales (Activa vs. Pasiva) y Spread ({horizonte_activo})",
            xaxis_title="Período", yaxis_title="Porcentaje (%) / p.p.",
            hovermode="x unified", template="plotly_dark",
            margin=dict(l=40, r=40, t=55, b=40),
            legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1)
        )
        col_lt_g2.plotly_chart(fig_tasas, use_container_width=True, key="chart_lt_tasas_spread")

        # Gráfico 3: Depósitos (Vista y Cuasidinero/Plazo) vs. Crédito al Sector Privado
        fig_dep_cred = crear_grafico_comparativo_multi({
            "cred": {**s_cred, "nombre": "Crédito al Sector Privado (Cuadro 42)", "datos": filtrar_datos_por_horizonte(s_cred["datos"], horizonte_activo)},
            "cuasi": {**s_cuasi, "nombre": "Cuasidinero / Depósitos a Plazo y Ahorro (Cuadro 35)", "datos": filtrar_datos_por_horizonte(s_cuasi["datos"], horizonte_activo)},
            "dep_v": {**s_dep_v, "nombre": "Depósitos a la Vista (Cuadro 35)", "datos": filtrar_datos_por_horizonte(s_dep_v["datos"], horizonte_activo)},
        }, f"Fondeo y Canal de Crédito: Depósitos vs. Crédito al Sector Privado ({horizonte_activo})", modo_escala="original")
        st.plotly_chart(fig_dep_cred, use_container_width=True, key="chart_lt_dep_cred")
    except Exception as e:
        st.error(f"Error cargando módulo de Liquidez & Tasas: {e}")

# ─── PESTAÑA: EVOLUCIÓN (MULTI-SERIE, BÚSQUEDA AVANZADA Y EXCEL) ─────
with tab_evolucion:
    st.subheader("Explorador y Comparador de Series Macroeconómicas")
    st.caption("Selecciona múltiples series para visualizarlas juntas, comparar su evolución y exportarlas a Excel (.xlsx).")

    if "series_seleccionadas_evolucion" not in st.session_state:
        st.session_state.series_seleccionadas_evolucion = ["reservas_internacionales", "liquidez_total_m2"]

    catalogo_items = herramientas.listar_series_catalogo()
    mapa_catalogo = {s["id"]: f"{s['nombre']} ({s.get('unidad', '')})" for s in catalogo_items}

    # 1. Búsqueda semántica avanzada (siglas y conceptos)
    with st.expander("🔍 Buscador Inteligente de Series (Siglas: IPX, IPC, ITI, WTI, ITER, PIB, etc.)", expanded=False):
        c_busq1, c_busq2 = st.columns([3, 1])
        texto_busqueda = c_busq1.text_input(
            "Buscar por sigla, nombre o palabra clave:",
            value="",
            placeholder="Ej: IPX, IPC, ITI, ITER, PIB, petróleo crudo, banano, tasas, crédito...",
            help="Reconoce siglas económicas (IPX: precios de exportación, IPC: inflación, ITI: términos de intercambio, WTI: petróleo) y combinaciones de palabras."
        )
        limite_res = c_busq2.selectbox("Máx. resultados:", [10, 20, 30], index=0)

        if texto_busqueda.strip():
            resultados_busq = herramientas.buscar_series(texto_busqueda, limit=limite_res, incluir_portal=True)
            if resultados_busq:
                st.markdown(f"**Coincidencias encontradas ({len(resultados_busq)}):**")
                for r in resultados_busq:
                    cid = r.get("clave", r.get("id"))
                    nombre_disp = f"**{r.get('nombre')}** [{r.get('cuadro', '')}] — *{r.get('unidad', '')}*"
                    col_r1, col_r2 = st.columns([4, 1])
                    col_r1.markdown(nombre_disp)
                    if cid not in st.session_state.series_seleccionadas_evolucion:
                        if col_r2.button("➕ Agregar", key=f"add_{cid}"):
                            st.session_state.series_seleccionadas_evolucion.append(cid)
                            st.rerun()
                    else:
                        col_r2.markdown("✅ *Agregada*")
            else:
                st.warning(f"No se encontraron series para '{texto_busqueda}'. Prueba con términos como: petroleo, inflacion, reservas, banano, credito.")

    # 2. Selector múltiple de series activas
    todas_opciones = dict(mapa_catalogo)
    for sid in st.session_state.series_seleccionadas_evolucion:
        if sid not in todas_opciones:
            try:
                res_temp = herramientas._resolver_serie(sid)
                todas_opciones[sid] = f"{res_temp.get('nombre', sid)} ({res_temp.get('unidad_display', '')})"
            except Exception:
                todas_opciones[sid] = sid

    col_sel1, col_sel2 = st.columns([3, 1])
    seleccion_activa = col_sel1.multiselect(
        "Series seleccionadas para comparar:",
        options=list(todas_opciones.keys()),
        default=[s for s in st.session_state.series_seleccionadas_evolucion if s in todas_opciones],
        format_func=lambda x: todas_opciones.get(x, x)
    )
    st.session_state.series_seleccionadas_evolucion = seleccion_activa

    modo_calc = col_sel2.radio(
        "Transformación matemática:",
        ["Nivel original", "Variación vs período anterior", "Variación interanual", "Diferencia interanual (p.p.)"]
    )
    m_transf = {
        "Nivel original": "ninguna",
        "Variación vs período anterior": "variacion_periodo",
        "Variación interanual": "variacion_interanual",
        "Diferencia interanual (p.p.)": "diferencia_interanual"
    }

    if not seleccion_activa:
        st.info("💡 Selecciona una o más series en el recuadro superior o utiliza el buscador para agregarlas.")
    else:
        series_cargadas = {}
        metadata_export = []

        for sid in seleccion_activa:
            try:
                s_data = herramientas.obtener_serie(sid, desde=fecha_desde, transformacion=m_transf[modo_calc])
                series_cargadas[sid] = s_data
                s_res = herramientas.resumen(sid, desde=fecha_desde)
                metadata_export.append({
                    "ID_Serie": sid,
                    "Nombre": s_data.get("nombre", sid),
                    "Unidad": s_data.get("unidad", ""),
                    "Cuadro_Oficial": s_data.get("cuadro", ""),
                    "Frecuencia": s_data.get("frecuencia", ""),
                    "Ruta_BCE": s_data.get("ruta", ""),
                    "Ultimo_Dato": s_res.get("ultimo_valor"),
                    "Periodo_Corte": s_res.get("ultimo_periodo"),
                    "Promedio": s_res.get("promedio"),
                    "Minimo": s_res.get("minimo"),
                    "Maximo": s_res.get("maximo")
                })
            except Exception as e:
                st.error(f"Error procesando serie '{sid}': {e}")

        unidades_en_pantalla = list({s.get("unidad", "") for s in series_cargadas.values()})
        c_opt1, c_opt2 = st.columns([2, 1])

        if len(series_cargadas) > 1:
            if len(unidades_en_pantalla) > 1:
                modo_escala = c_opt2.selectbox(
                    "Manejo de escalas y unidades:",
                    ["Doble escala (Eje secundario)", "Índice Base 100 (Evolución relativa)", "Escala unificada"],
                    index=0
                )
                escala_key = "secundario" if "Doble" in modo_escala else ("base100" if "Base 100" in modo_escala else "original")
            else:
                modo_escala = c_opt2.selectbox(
                    "Manejo de escalas:",
                    ["Escala original", "Índice Base 100 (Evolución relativa)"],
                    index=0
                )
                escala_key = "base100" if "Base 100" in modo_escala else "original"
        else:
            escala_key = "original"

        # 3. Gráfico conjunto
        fig_comparativa = crear_grafico_comparativo_multi(
            series_cargadas,
            titulo=f"Evolución Comparativa ({modo_calc} — {horizonte_activo})",
            modo_escala=escala_key
        )
        st.plotly_chart(fig_comparativa, use_container_width=True, key="chart_evol_comp")

        # 4. Fichas técnicas resumen
        st.markdown("#### Ficha Técnica de las Series Seleccionadas")
        cols_metricas = st.columns(min(len(series_cargadas), 4))
        for idx, (sid, s_obj) in enumerate(series_cargadas.items()):
            col_target = cols_metricas[idx % len(cols_metricas)]
            meta_it = next((m for m in metadata_export if m["ID_Serie"] == sid), {})
            corte_ev = formatear_fecha_corte(str(meta_it.get("Periodo_Corte", "N/D")))
            col_target.metric(
                label=f"{s_obj.get('nombre', sid)[:26]}  ·  Corte: {corte_ev}",
                value=f"{meta_it.get('Ultimo_Dato', 0):,.2f} {s_obj.get('unidad', '')}",
                delta=f"Prom ({horizonte_activo}): {meta_it.get('Promedio', 0):,.2f}",
                border=True
            )

        # 5. Tabla consolidada y botones de descarga
        st.markdown("---")
        st.markdown("#### Datos Consolidados y Exportación Oficial")

        periodos_unicos = sorted(list({
            d["periodo_col"]
            for s in series_cargadas.values()
            for d in s.get("datos", [])
            if d.get("valor") is not None
        }))

        filas_tabla = []
        for p in periodos_unicos:
            fila = {"Período": p}
            for sid, s in series_cargadas.items():
                col_n = f"{s.get('nombre', sid)} ({s.get('unidad', '')})"
                val = next((d.get("valor") for d in s.get("datos", []) if d.get("periodo_col") == p), None)
                fila[col_n] = val
            filas_tabla.append(fila)

        df_consolidado = pd.DataFrame(filas_tabla)

        with st.expander("📊 Ver tabla de datos alineada", expanded=True):
            st.dataframe(df_consolidado, use_container_width=True)

        c_down1, c_down2 = st.columns([1, 1])
        data_bytes, filename, mime_type, label = exportar_datos_series(series_cargadas, metadata_export)
        c_down1.download_button(
            label=label,
            data=data_bytes,
            file_name=filename,
            mime=mime_type,
            use_container_width=True
        )

        csv_bytes = df_consolidado.to_csv(index=False).encode('utf-8')
        c_down2.download_button(
            label="📥 Descargar datos (.csv)",
            data=csv_bytes,
            file_name=f"series_macro_bce_{len(series_cargadas)}.csv",
            mime="text/csv",
            use_container_width=True
        )

# ─── PESTAÑA 4: AGENTE IA (CHATBOT SIN PEDIDO DE CLAVES) ──────────────
with tab_agente:
    st.subheader("💬 Asistente IA de Estadísticas Oficiales")
    st.markdown(
        "> **Cero Alucinaciones:** Consulta en tiempo real las series del Banco Central del Ecuador (**BCE Data**). "
        "Las cuentas y datos son computados en Python para garantizar 100% de exactitud matemática."
    )

    # Botones de sugerencias rápidas
    ca1, ca2, ca3, ca4 = st.columns(4)
    p1 = ca1.button("🥇 Inflación: año más alto")
    p2 = ca2.button("💵 Saldo de Reservas (RI)")
    p3 = ca3.button("🛢️ Petróleo: índice en septiembre")
    p4 = ca4.button("🚢 Exportaciones crudo en enero 2024")

    if "messages" not in st.session_state:
        st.session_state.messages = [
            {
                "role": "assistant",
                "content": (
                    "¡Hola! Soy tu asistente sobre las estadísticas oficiales del Banco Central del Ecuador (**BCE Data**).\n\n"
                    "Puedes consultarme directamente en lenguaje natural:\n"
                    "- *'Cuál fue el valor de las exportaciones de petróleo en enero 2024'*\n"
                    "- *'Cuál fue el índice de precios del petróleo en septiembre'*\n"
                    "- *'Cuál fue el año con mayor inflación'*\n"
                    "- *'A cuánto ascienden las reservas internacionales'*\n"
                    "- *'Compará exportaciones e importaciones de los últimos años'*"
                )
            }
        ]

    # Renderizar historial de mensajes
    for idx_m, m in enumerate(st.session_state.messages):
        with st.chat_message(m["role"]):
            st.markdown(m["content"])

            if m.get("trazabilidad"):
                with st.expander("🛠️ Ver herramientas ejecutadas"):
                    st.json(m["trazabilidad"])

            series_render = m.get("series_consultadas", [])
            if series_render:
                with st.expander("📈 Ver gráfico interactivo de la serie consultada", expanded=False):
                    for idx_s, sid in enumerate(series_render[:2]):
                        try:
                            s_data = herramientas.obtener_serie(sid, desde=fecha_desde)
                            fig_s = crear_grafico_lineas(s_data["datos"], titulo=f"{s_data['nombre']}", unidad=s_data["unidad"])
                            st.plotly_chart(fig_s, use_container_width=True, key=f"hist_chart_{idx_m}_{idx_s}")
                        except Exception:
                            pass

    prompt = None
    if p1: prompt = "¿Cuál fue el año con mayor inflación?"
    elif p2: prompt = "¿A cuánto ascienden las reservas internacionales?"
    elif p3: prompt = "Cuál fue el índice de precios del petróleo en septiembre"
    elif p4: prompt = "Cuál fue el valor de las exportaciones de petróleo crudo en enero 2024"

    chat_in = st.chat_input("Escribe tu pregunta sobre las estadísticas del BCE...")
    if chat_in: prompt = chat_in

    if prompt:
        st.session_state.messages.append({"role": "user", "content": prompt})
        with st.chat_message("user"):
            st.markdown(prompt)

        with st.chat_message("assistant"):
            with st.spinner("Consultando BCE Data y computando cifras exactas..."):
                # Historial de conversación para memoria de contexto estilo Macro Argentina
                historial_conversacion = [
                    {"role": ("user" if m.get("role") == "user" else "model"), "content": m.get("content", "")}
                    for m in st.session_state.messages[:-1]
                    if m.get("content")
                ]
                res_ag = agente.responder(prompt, historial=historial_conversacion)

            # Renderizado fuera del spinner para evitar condiciones de carrera en el DOM de React (removeChild)
            st.markdown(res_ag["respuesta"])

            if res_ag.get("trazabilidad"):
                with st.expander("🛠️ Ver herramientas ejecutadas"):
                    st.json(res_ag["trazabilidad"])

            series_render = res_ag.get("series_consultadas", [])
            if series_render:
                with st.expander("📈 Ver gráfico interactivo de la serie consultada", expanded=True):
                    for idx_live, sid in enumerate(series_render[:2]):
                        try:
                            s_data = herramientas.obtener_serie(sid, desde=fecha_desde)
                            fig_s = crear_grafico_lineas(s_data["datos"], titulo=f"{s_data['nombre']}", unidad=s_data["unidad"])
                            st.plotly_chart(fig_s, use_container_width=True, key=f"live_chart_{idx_live}")
                        except Exception:
                            pass

        st.session_state.messages.append({
            "role": "assistant",
            "content": res_ag["respuesta"],
            "trazabilidad": res_ag.get("trazabilidad"),
            "series_consultadas": res_ag.get("series_consultadas")
        })

# ─── PESTAÑA 5: EXPLORAR TODO BCE DATA ───────────────────────────────
with tab_explorar:
    st.subheader("🔎 Explorador Completo de BCE Data (81 Cuadros Oficiales)")
    st.caption("Navega por cualquiera de los 81 cuadros oficiales del Banco Central del Ecuador y grafica en vivo series directas.")
    try:
        cuadros = obtener_cuadros_cached()
        opts_cuadros = {f"{c['desc_clasificador']} (ID: {c['id_grupo']})": c['id_grupo'] for c in cuadros}
        sel_c_txt = st.selectbox("Seleccione un Cuadro Oficial:", list(opts_cuadros.keys()))
        gid = opts_cuadros[sel_c_txt]

        bundle = obtener_bundle_cached(gid)
        frecuencias = bundle.get("frecuencias", [])
        unidades_dict = bundle.get("unidades", {})

        st.info(f"**Cuadro:** {bundle.get('context', {}).get('nom_alias_grupo', '')} | **Rango:** {bundle.get('range', {}).get('minYm')} a {bundle.get('range', {}).get('maxYm')}")

        cf1, cf2 = st.columns(2)
        frec = cf1.selectbox("Frecuencia:", frecuencias if frecuencias else ["Mensual"])
        unis = unidades_dict.get(frec, ["Default"])
        uni_sel = cf2.selectbox("Unidad:", unis if unis else ["Default"])

        # Consultar el grid oficial para obtener las filas que realmente tienen datos
        grid = obtener_grid_cached(gid, frec, uni_sel)
        cols_grid = grid.get("columns") or grid.get("cols") or []
        rows_grid = grid.get("rows") or []

        # Filtrar filas que tienen datos numéricos registrados
        filas_con_datos = [
            r for r in rows_grid
            if isinstance(r.get("values"), dict) and any(v not in (None, "", "-") for v in r["values"].values())
        ]

        if filas_con_datos:
            opts_filas = {}
            for r in filas_con_datos:
                lbl = r.get("label") or r.get("ruta") or "Serie sin nombre"
                ruta = r.get("ruta")
                desc = f"{lbl}  [Ruta: {ruta}]" if ruta and ruta != lbl else lbl
                opts_filas[desc] = r

            fila_txt = st.selectbox("Fila/Serie disponible con datos:", list(opts_filas.keys()))
            row_sel = opts_filas[fila_txt]
            token_sel = row_sel.get("token")
            clave_gen = f"bce:{gid}:{frec}:{uni_sel}:{token_sel}"

            col_acc1, col_acc2 = st.columns([1, 1])
            graficar_btn = col_acc1.button("🚀 Consultar y Graficar en Vivo", use_container_width=True, key="btn_graficar_vivo")

            ya_en_evolucion = clave_gen in st.session_state.series_seleccionadas_evolucion
            if ya_en_evolucion:
                col_acc2.button("✅ Ya está en Evolución", disabled=True, use_container_width=True, key="btn_ya_en_evol")
            else:
                if col_acc2.button("➕ Enviar a pestaña Evolución", use_container_width=True, key="btn_enviar_a_evol"):
                    st.session_state.series_seleccionadas_evolucion.append(clave_gen)
                    st.toast("¡Serie agregada exitosamente a la pestaña de Evolución!", icon="✅")
                    st.rerun()

            st.caption(f"**Identificador oficial para el Asistente:** `{clave_gen}`")

            # Ejecutar consulta y graficar
            if graficar_btn or st.session_state.get(f"visto_{clave_gen}"):
                st.session_state[f"visto_{clave_gen}"] = True
                datos_serie = client._valores_fila(row_sel, cols_grid)
                df_live = pd.DataFrame(datos_serie).dropna(subset=["valor"])
                if not df_live.empty:
                    fig_live = crear_grafico_lineas(
                        datos_serie,
                        titulo=f"{row_sel.get('label', 'Serie')} ({uni_sel})",
                        unidad=uni_sel,
                        color="#FFB703"
                    )
                    st.plotly_chart(fig_live, use_container_width=True, key=f"chart_exp_live_{token_sel}")
                    st.dataframe(df_live, use_container_width=True)
                else:
                    st.warning("No hay valores numéricos disponibles en el rango para esta serie.")
        else:
            st.warning(f"No se encontraron series con datos en el Cuadro {gid} para {frec} con unidad '{uni_sel}'. Prueba seleccionando otra unidad o frecuencia.")
    except Exception as e:
        st.error(f"Error explorando catálogo: {e}")
