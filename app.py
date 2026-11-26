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
from datos import (
    BCEDataClient,
    CATALOGO,
    NOMBRES,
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
    page_title="Macro Ecuador | BCEData",
    page_icon="🇪🇨",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Inyección de directivas anti-traducción y protección del árbol DOM de React (previene errores removeChild)
st.markdown(
    """
    <meta name="google" content="notranslate" />
    <meta http-equiv="Content-Language" content="es" />
    <div translate="no" class="notranslate" style="display:none"></div>
    <script>
        try {
            document.documentElement.setAttribute('translate', 'no');
            document.documentElement.classList.add('notranslate');
            if (window.parent && window.parent.document) {
                window.parent.document.documentElement.setAttribute('translate', 'no');
                window.parent.document.documentElement.classList.add('notranslate');
            }
        } catch (e) {}
    </script>
    """,
    unsafe_allow_html=True
)

# =====================================================================
# INICIALIZACIÓN CON CACHÉ DE RECURSOS
# =====================================================================
@st.cache_resource
def init_app():
    c = BCEDataClient()
    h = HerramientasBCE(client=c)
    a = AgenteBCE(herramientas=h)
    return c, h, a

client, herramientas, agente = init_app()

# =====================================================================
# FUNCIONES AUXILIARES DE VISUALIZACIÓN (PLOTLY)
# =====================================================================
COLORES_PALETA = [
    "#00B4D8", "#FFB703", "#FB8500", "#2EC4B6", "#E63946",
    "#9D4EDD", "#06D6A0", "#118AB2", "#EF476F", "#FFD166"
]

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
            y_title_text = "Índice Base 100 (Evolución relativa)"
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
        margin=dict(l=40, r=40, t=50, b=40),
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
# BARRA LATERAL (SIDEBAR) - LIMPIA Y PROFESIONAL
# =====================================================================
st.sidebar.title("🇪🇨 Macro Ecuador")
st.sidebar.caption("Estadísticas Oficiales de BCE Data")
st.sidebar.markdown("---")

st.sidebar.subheader("⚙️ Filtros de Consulta")
fecha_desde = st.sidebar.text_input("Histórico desde (YYYY-MM):", value="2000-01")

if st.sidebar.button("🔄 Actualizar y limpiar caché", use_container_width=True):
    client.clear_cache()
    st.cache_data.clear()
    st.sidebar.success("Caché limpiada y datos re-sincronizados.")

st.sidebar.markdown("---")
st.sidebar.info(
    "💡 **Conexión en Vivo con BCE Data:** Acceso directo y abierto a más de 6,000 series oficiales. "
    "Todos los cálculos estadísticos, variaciones y rankings se computan en Python."
)

st.sidebar.markdown(
    """
    **Fuente Oficial:**
    - **API BCE Data:** `contenido.bce.fin.ec/wp-json/bcedata/v1`
    - **Moneda:** USD (Dolarización ecuatoriana).
    - **Precisión:** Fórmulas analíticas deterministas.
    """
)

# =====================================================================
# ENCABEZADO Y PESTAÑAS PRINCIPALES
# =====================================================================
st.title("🇪🇨 Tablero Macroeconómico del Ecuador")
st.markdown("Consulta interactiva de series temporales y asistente inteligente sobre **BCE Data**.")

tab_panorama, tab_inflacion, tab_evolucion, tab_agente, tab_explorar = st.tabs([
    "📊 Panorama",
    "📈 Inflación & Precios",
    "🔍 Evolución",
    "💬 Agente IA",
    "🔎 Explorar BCE Data"
])

# ─── PESTAÑA 1: PANORAMA ─────────────────────────────────────────────
with tab_panorama:
    st.subheader("Resumen Macroeconómico de Coyuntura")
    st.caption("Últimos datos oficiales publicados en BCE Data.")
    c1, c2, c3 = st.columns(3)
    c4, c5, c6 = st.columns(3)

    try:
        r_inf = herramientas.resumen("ipc_inflacion_anual")
        c1.metric("Inflación Anual (IPC)", f"{r_inf['ultimo_valor']:.2f}%", f"{r_inf['cambio_absoluto']:+.2f} p.p. vs inicio", help=f"Corte: {r_inf['ultimo_periodo']}")
    except Exception as e:
        c1.error(f"Error IPC: {e}")

    try:
        r_rin = herramientas.resumen("reservas_internacionales")
        c2.metric("Reservas Internacionales (RI)", f"${r_rin['ultimo_valor']:,.1f} M", f"{r_rin['cambio_porcentual']:+.1f}% histórico", help=f"Corte: {r_rin['ultimo_periodo']}")
    except Exception as e:
        c2.error(f"Error RIN: {e}")

    try:
        r_m2 = herramientas.resumen("liquidez_total_m2")
        c3.metric("Liquidez Total (M2)", f"${r_m2['ultimo_valor']:,.1f} M", f"Corte: {r_m2['ultimo_periodo']}")
    except Exception as e:
        c3.error(f"Error M2: {e}")

    try:
        r_tas = herramientas.resumen("tasa_activa_referencial")
        c4.metric("Tasa Activa Referencial", f"{r_tas['ultimo_valor']:.2f}%", f"Período: {r_tas['ultimo_periodo']}")
    except Exception as e:
        c4.error(f"Error Tasa: {e}")

    try:
        r_bal = herramientas.resumen("balanza_comercial_total")
        c5.metric("Balanza Comercial Total", f"${r_bal['ultimo_valor']:,.1f} M", f"Saldo: {r_bal['ultimo_periodo']}")
    except Exception as e:
        c5.error(f"Error Balanza: {e}")

    try:
        r_emb = herramientas.resumen("riesgo_pais_embi")
        c6.metric("Riesgo País (EMBI+)", f"{r_emb['ultimo_valor']:,.0f} pts", f"Corte: {r_emb['ultimo_periodo']}")
    except Exception as e:
        c6.error(f"Error EMBI: {e}")

    st.markdown("---")
    st.subheader("Evolución de Indicadores Clave")
    p_col1, p_col2 = st.columns(2)
    try:
        s_inf = herramientas.obtener_serie("ipc_inflacion_anual", desde=fecha_desde)
        fig_inf = crear_grafico_lineas(s_inf["datos"], "Inflación Anual (%)", "%", color="#E63946")
        p_col1.plotly_chart(fig_inf, use_container_width=True, key="chart_pan_inf")
    except Exception:
        pass

    try:
        s_rin = herramientas.obtener_serie("reservas_internacionales", desde=fecha_desde)
        fig_rin = crear_grafico_lineas(s_rin["datos"], "Reservas Internacionales (Millones USD)", "M USD", color="#2EC4B6")
        p_col2.plotly_chart(fig_rin, use_container_width=True, key="chart_pan_rin")
    except Exception:
        pass

# ─── PESTAÑA 2: INFLACIÓN & PRECIOS ──────────────────────────────────
with tab_inflacion:
    st.subheader("Dinámica de Precios e Inflación (IPC - Cuadro 63)")
    try:
        col_i1, col_i2, col_i3 = st.columns(3)
        res_anual = herramientas.resumen("ipc_inflacion_anual")
        res_men = herramientas.resumen("ipc_inflacion_mensual")
        res_acu = herramientas.resumen("ipc_inflacion_acumulada")

        col_i1.metric("Variación Anual", f"{res_anual['ultimo_valor']:.2f}%", f"Promedio: {res_anual['promedio']:.2f}%", help=f"Corte: {res_anual['ultimo_periodo']}")
        col_i2.metric("Variación Mensual", f"{res_men['ultimo_valor']:.2f}%", f"Corte: {res_men['ultimo_periodo']}")
        col_i3.metric("Variación Acumulada", f"{res_acu['ultimo_valor']:.2f}%", f"Corte: {res_acu['ultimo_periodo']}")

        s_anual = herramientas.obtener_serie("ipc_inflacion_anual", desde=fecha_desde)
        s_men = herramientas.obtener_serie("ipc_inflacion_mensual", desde=fecha_desde)
        s_acu = herramientas.obtener_serie("ipc_inflacion_acumulada", desde=fecha_desde)

        fig_ipc_comp = crear_grafico_comparativo_multi({
            "Variación Anual": s_anual,
            "Variación Mensual": s_men,
            "Variación Acumulada": s_acu
        }, "Comparativa de Métricas de Inflación IPC", modo_escala="original")
        st.plotly_chart(fig_ipc_comp, use_container_width=True, key="chart_ipc_comp")
    except Exception as e:
        st.error(f"Error cargando módulo inflación: {e}")

# ─── PESTAÑA 3: EVOLUCIÓN (MULTI-SERIE, BÚSQUEDA AVANZADA Y EXCEL) ────
with tab_evolucion:
    st.subheader("Explorador y Comparador de Series Macroeconómicas")
    st.caption("Selecciona múltiples series para visualizarlas juntas, comparar su evolución y exportarlas a Excel (.xlsx).")

    # Inicializar estado para selección dinámica de series
    if "series_seleccionadas_evolucion" not in st.session_state:
        st.session_state.series_seleccionadas_evolucion = ["ipc_inflacion_anual", "tasa_activa_referencial"]

    catalogo_items = herramientas.listar_series_catalogo()
    mapa_catalogo = {s["id"]: f"{s['nombre']} ({s.get('unidad', '')})" for s in catalogo_items}

    # 1. Búsqueda semántica avanzada (siglas y conceptos)
    with st.expander("🔍 Buscador Inteligente de Series (Siglas: IPX, IPC, ITI, WTI, etc.)", expanded=False):
        c_busq1, c_busq2 = st.columns([3, 1])
        texto_busqueda = c_busq1.text_input(
            "Buscar por sigla, nombre o palabra clave:",
            value="",
            placeholder="Ej: IPX, IPC, ITI, petróleo crudo, banano, tasas, crédito...",
            help="Reconoce siglas económicas (IPX: precios de exportación, IPC: inflación, ITI: tasas de interés, WTI: petróleo) y combinaciones de palabras."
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
    # Asegurar que todas las series seleccionadas tengan etiqueta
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
        # Cargar datos de todas las series seleccionadas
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

        # Control de escala comparativa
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
            titulo=f"Evolución Comparativa ({modo_calc})",
            modo_escala=escala_key
        )
        st.plotly_chart(fig_comparativa, use_container_width=True, key="chart_evol_comp")

        # 4. Fichas técnicas resumen
        st.markdown("#### Ficha Técnica de las Series Seleccionadas")
        cols_metricas = st.columns(min(len(series_cargadas), 4))
        for idx, (sid, s_obj) in enumerate(series_cargadas.items()):
            col_target = cols_metricas[idx % len(cols_metricas)]
            meta_it = next((m for m in metadata_export if m["ID_Serie"] == sid), {})
            col_target.metric(
                label=s_obj.get("nombre", sid)[:28],
                value=f"{meta_it.get('Ultimo_Dato', 0):,.2f} {s_obj.get('unidad', '')}",
                delta=f"Corte: {meta_it.get('Periodo_Corte', 'N/D')}"
            )

        # 5. Tabla consolidada y botones de descarga
        st.markdown("---")
        st.markdown("#### Datos Consolidados y Exportación Oficial")

        # Construir DataFrame consolidado alineado por fecha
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

        # Mostrar tabla interactiva
        with st.expander("📊 Ver tabla de datos alineada", expanded=True):
            st.dataframe(df_consolidado, use_container_width=True)

        # Botones de descarga Excel y CSV (sin errores ni advertencias de openpyxl)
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
        cuadros = client.get_cuadros()
        opts_cuadros = {f"{c['desc_clasificador']} (ID: {c['id_grupo']})": c['id_grupo'] for c in cuadros}
        sel_c_txt = st.selectbox("Seleccione un Cuadro Oficial:", list(opts_cuadros.keys()))
        gid = opts_cuadros[sel_c_txt]

        bundle = client.get_bundle(gid)
        frecuencias = bundle.get("frecuencias", [])
        unidades_dict = bundle.get("unidades", {})

        st.info(f"**Cuadro:** {bundle.get('context', {}).get('nom_alias_grupo', '')} | **Rango:** {bundle.get('range', {}).get('minYm')} a {bundle.get('range', {}).get('maxYm')}")

        cf1, cf2 = st.columns(2)
        frec = cf1.selectbox("Frecuencia:", frecuencias if frecuencias else ["Mensual"])
        unis = unidades_dict.get(frec, ["Default"])
        uni_sel = cf2.selectbox("Unidad:", unis if unis else ["Default"])

        # Consultar el grid oficial para obtener las filas que realmente tienen datos
        grid = client.get_grid(gid, frecuencia=frec, unidad=uni_sel)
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
