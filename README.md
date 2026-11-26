# Tablero Macroeconómico del Ecuador (BCEData)

Tablero interactivo de seguimiento económico, coyuntura macroeconómica y análisis conversacional con IA conectado en tiempo real a la API pública de **[BCE Data](https://contenido.bce.fin.ec/bcedata/)** del **Banco Central del Ecuador**.

Inspirado en la arquitectura y estética moderna de *Macro Argentina*, optimizado para despliegue ágil en **Streamlit Cloud**.

---

## 🚀 Características Principales

1. **📊 Panorama Macroeconómico:**
   - Métricas y tarjetas de coyuntura en tiempo real (Reservas Internacionales, Liquidez M2, Inflación, Tasa Activa, Riesgo País).
2. **📈 Inflación y Precios:**
   - Seguimiento mensual, interanual y acumulado del IPC (Índice de Precios al Consumidor).
3. **🔍 Explorador de Series (Evolución):**
   - Catálogo pre-indexado con **3,637 series oficiales** de los **81 cuadros** del BCE con carga instantánea (16 ms).
   - Filtros de fecha, modos de cálculo (original, variación mensual, variación interanual) y exportación directa a CSV.
4. **🤖 Agente Conversacional Especializado:**
   - Asistente de IA basado en Google Gemini con delimitación temática estricta a la economía del Ecuador.
   - **Grounding estricto en BCEData:** cero alucinaciones cuantitativas; todas las cifras provienen exclusivamente de los datos oficiales del Banco Central.
   - Búsqueda con resolución exacta (ej. `ITER Efectivo Real`) y desglose completo de familias de series (`IPX`, `IPM`, etc.).
   - Análisis de hitos macroeconómicos por períodos presidenciales sustentados en series históricas.

---

## 📂 Estructura del Repositorio

```text
tablero-bce/
├── .streamlit/
│   └── config.toml          # Configuración visual y tema oscuro
├── agent.py                 # Agente IA con guardrails de dominio y herramientas BCEData
├── app.py                   # Aplicación principal de Streamlit (interfaz y visualización)
├── datos.py                 # Conector API BCEData, indexador de 81 cuadros y cálculo
├── indice_bce_cache.json    # Índice completo pre-construido de 3,637 series oficiales
├── requirements.txt         # Dependencias optimizadas para Streamlit Cloud
├── streamlit_app.py         # Entrypoint estándar para Streamlit Community Cloud
├── .gitignore               # Exclusión segura de credenciales locales y caché
└── README.md                # Documentación del proyecto
```

---

## 🛠️ Instalación y Ejecución Local

### 1. Clonar o descargar el repositorio
```bash
git clone https://github.com/<tu-usuario>/tablero-bce.git
cd tablero-bce
```

### 2. Instalar dependencias
```bash
pip install -r requirements.txt
```

### 3. Configurar API Key de Gemini
Crea el archivo `.streamlit/secrets.toml` con tu clave de Vertex AI / Google Gemini:
```toml
GEMINI_API_KEY = "tu_api_key_aqui"
```

### 4. Iniciar la aplicación
```bash
streamlit run app.py
```

La aplicación se abrirá en `http://localhost:8501`.

---

## ☁️ Despliegue en Streamlit Community Cloud

1. Sube este repositorio a tu cuenta de **GitHub**.
2. Ingresa a [share.streamlit.io](https://share.streamlit.io/) y crea una nueva aplicación.
3. Configuración del despliegue:
   - **Repository:** `<tu-usuario>/tablero-bce`
   - **Branch:** `main` (o `master`)
   - **Main file path:** `streamlit_app.py` (o `app.py`)
4. En **Advanced settings → Secrets**, agrega:
   ```toml
   GEMINI_API_KEY = "tu_api_key_aqui"
   ```
5. Haz clic en **Deploy**. ¡Listo!
