import streamlit as st
import cv2
import numpy as np
import pandas as pd
import joblib
import base64
from io import BytesIO
from datetime import datetime
from PIL import Image
from skimage.feature import graycomatrix, graycoprops

# 1. CONFIGURACIÓN DE PÁGINA INSTITUCIONAL UNAD / SIPROINT
st.set_page_config(
    page_title="Clasificador de imágenes de la hoja de fresa para determinar enfermedades como la viruela, antracnosis, oídio o no reconocida, mediante el algoritmo KNN a campo abierto en Pamplona, Norte de Santander",
    page_icon="🍓",
    layout="wide"
)

# 2. INYECCIÓN DE ESTILOS CSS
st.markdown("""
    <style>
    .header-box {
        background: linear-gradient(135deg, #09111e 0%, #102a43 60%, #1e3a5f 100%);
        border: 1px solid #1f3a5f;
        border-left: 6px solid #00f5d4;
        padding: 24px 28px;
        border-radius: 12px;
        color: #ffffff;
        margin-bottom: 20px;
        box-shadow: 0 8px 24px rgba(0, 245, 212, 0.12);
    }
    .header-box h1 { color: #00f5d4 !important; font-size: 2.0rem; font-weight: 700; margin-bottom: 6px; }
    .header-box h3 { color: #e2e8f0 !important; font-size: 1.1rem; font-weight: 500; margin-bottom: 6px; }
    .header-box p  { color: #94a3b8 !important; font-size: 0.92rem; }
    .resultado-card {
        background: #0f172a;
        border: 1px solid #1e293b;
        padding: 18px 22px;
        border-radius: 10px;
        margin-bottom: 20px;
    }
    .resultado-label { font-size: 0.82rem; color: #00b4d8; font-weight: 700; text-transform: uppercase; letter-spacing: 1px; }
    .resultado-valor { color: #f8fafc; font-size: 1.8rem; font-weight: 700; margin-top: 4px; }
    .protocol-banner {
        background: rgba(2, 132, 199, 0.12);
        border: 1px solid #0284c7;
        border-left: 5px solid #38bdf8;
        padding: 14px 18px;
        border-radius: 8px;
        margin-bottom: 18px;
        font-size: 0.92rem;
    }
    </style>
""", unsafe_allow_html=True)

# 3. VENTANA EMERGENTE (MODAL) DE ADVERTENCIA Y PARÁMETROS DE CAPTURA FOTOGRÁFICA
@st.dialog("⚠️ Protocolo Obligatorio de Captura Fotográfica", width="large")
def mostrar_advertencia_captura():
    st.markdown("""
    Antes de capturar con la cámara o cargar la fotografía de la hoja de fresa (*Fragaria × ananassa*), asegúrese de cumplir estrictamente con los siguientes **5 parámetros técnicos** para garantizar la precisión del algoritmo **KNN**:
    """)
    st.info("""
    1. **📐 Ángulo Cenital (90°):** Ubique la cámara completamente paralela y perpendicular al plano horizontal de la hoja (toma cenital directa).
    2. **📏 Distancia Focal (20 cm ± 2 cm):** Mantenga el lente a una distancia aproximada de **20 centímetros**, logrando que el foliolo ocupe al menos el **70 % del encuadre**.
    3. **⬜ Fondo Blanco Mate Antirreflejo:** Coloque una cartulina u hoja blanca opaca detrás de la hoja para aislarla del suelo, sombras y malezas.
    4. **☀️ Iluminación Natural Difusa:** Realice la toma preferiblemente entre **9:00 a.m. – 11:30 a.m.** o **2:00 p.m. – 4:00 p.m.** Evite el sol directo de mediodía o el uso de flash que genere brillos especulares.
    5. **🔍 Enfoque Nítido:** Toque la pantalla sobre la lesión o el centro de la lámina foliar antes de disparar para evitar desenfoque de movimiento.
    """)
    st.warning("Nota: Las fotografías borrosas, objetos ajenos al cultivo o iluminación deficiente serán clasificados automáticamente como **No reconocida / Dudosa**.")
    if st.button("✅ Entendido, cumpliré con los parámetros", type="primary", use_container_width=True):
        st.session_state["protocolo_aceptado"] = True
        st.rerun()

if "protocolo_aceptado" not in st.session_state:
    st.session_state["protocolo_aceptado"] = False

if not st.session_state["protocolo_aceptado"]:
    mostrar_advertencia_captura()

# 4. BARRA LATERAL TÉCNICA E INSTITUCIONAL
with st.sidebar:
    st.title("Semillero SIPROINT - UNAD")
    st.markdown("**Proyecto de Grado:** Clasificador de imágenes foliares en fresa")
    st.markdown("**Ubicación:** Pamplona, Norte de Santander")
    st.markdown("**Algoritmo:** K-Nearest Neighbors (KNN)")
    st.markdown("**Descriptores:** Color (HSV) + Textura (GLCM)")
    st.divider()
    if st.button("📋 Ver Guía de Toma de Foto", use_container_width=True):
        mostrar_advertencia_captura()
    st.divider()
    st.subheader("Categorías de Referencia")
    st.markdown("""
    - 🟢 **Sana**
    - 🟣 **Viruela** (*Ramularia tulasnei*)
    - 🟤 **Antracnosis** (*Colletotrichum spp.*)
    - ⚪ **Oídio** (*Podosphaera aphanis*)
    - ❓ **No reconocida / Dudosa**
    """)
    st.divider()
    st.caption("Prototipo desarrollado por Marlon Ivan Rozo Torres — ECBTI UNAD.")

# 5. BANNER PRINCIPAL
st.markdown("""
    <div class="header-box">
        <h1>🍓 Clasificador de Imágenes de la Hoja de Fresa</h1>
        <h3>Detección de viruela, antracnosis, oídio o imágenes no reconocidas mediante KNN</h3>
        <p>Prototipo para cultivos a campo abierto en el municipio de Pamplona, Norte de Santander.</p>
    </div>
""", unsafe_allow_html=True)

st.markdown("""
    <div class="protocol-banner">
        <strong>📸 Recordatorio de Captura:</strong> Toma cenital a <strong>90°</strong> | Distancia de <strong>20 cm</strong> | <strong>Fondo blanco mate</strong> | Luz natural sin flash ni sombras fuertes.
    </div>
""", unsafe_allow_html=True)

# 6. CARGA DE MODELOS SERIALIZADOS (.pkl)
@st.cache_resource
def cargar_archivos():
    modelo = joblib.load("modelo_knn_fresa.pkl")
    scaler = joblib.load("escalador_caracteristicas.pkl")
    return modelo, scaler

try:
    modelo, scaler = cargar_archivos()
    st.sidebar.success("Modelo KNN activo y conectado")
except Exception as e:
    st.error(f"Error al cargar los archivos .pkl: {e}")
    st.stop()

# 7. PIPELINE DE PROCESAMIENTO Y VALIDACIÓN DE TEJIDO FOLIAR
def segmentar_hoja(img_rgb):
    hsv = cv2.cvtColor(img_rgb, cv2.COLOR_RGB2HSV)
    # Rango cromático de tejido vegetal (verde sano, amarillento clorótico y tonos foliares)
    lim_inf = np.array([18, 35, 30])
    lim_sup = np.array([92, 255, 255])
    mascara = cv2.inRange(hsv, lim_inf, lim_sup)
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    mascara = cv2.morphologyEx(mascara, cv2.MORPH_CLOSE, kernel, iterations=2)
    mascara = cv2.morphologyEx(mascara, cv2.MORPH_OPEN, kernel, iterations=1)
    return mascara

def extraer_vector(img_rgb):
    img_redim = cv2.resize(img_rgb, (512, 512), interpolation=cv2.INTER_AREA)
    mascara = segmentar_hoja(img_redim)
    pixeles = mascara > 0
    total_pixeles = 512 * 512
    porcentaje_foliar = (np.sum(pixeles) / total_pixeles) * 100.0

    # Si hay menos del 8% de área vegetal, calculamos sobre toda la imagen solo para mostrar métricas,
    # pero marcamos es_hoja_valida = False
    es_hoja_valida = porcentaje_foliar >= 8.0
    if np.sum(pixeles) < 1000:
        pixeles = np.ones((512, 512), dtype=bool)

    img_hsv = cv2.cvtColor(img_redim, cv2.COLOR_RGB2HSV)
    h_media, h_std = float(np.mean(img_hsv[:, :, 0][pixeles])), float(np.std(img_hsv[:, :, 0][pixeles]))
    s_media, s_std = float(np.mean(img_hsv[:, :, 1][pixeles])), float(np.std(img_hsv[:, :, 1][pixeles]))
    v_media, v_std = float(np.mean(img_hsv[:, :, 2][pixeles])), float(np.std(img_hsv[:, :, 2][pixeles]))

    img_gris = cv2.cvtColor(img_redim, cv2.COLOR_RGB2GRAY)
    cuantizada = (img_gris // 4).astype(np.uint8)
    glcm = graycomatrix(cuantizada, distances=[1], angles=[0, np.pi/4, np.pi/2, 3*np.pi/4], levels=64, symmetric=True, normed=True)

    contraste    = float(np.mean(graycoprops(glcm, 'contrast')))
    disimilitud  = float(np.mean(graycoprops(glcm, 'dissimilarity')))
    homogeneidad = float(np.mean(graycoprops(glcm, 'homogeneity')))
    energia      = float(np.mean(graycoprops(glcm, 'energy')))
    correlacion  = float(np.mean(graycoprops(glcm, 'correlation')))

    vector = [h_media, h_std, s_media, s_std, v_media, v_std, contraste, disimilitud, homogeneidad, energia, correlacion]
    nombres = ['H Media', 'H Desv', 'S Media', 'S Desv', 'V Media', 'V Desv', 'Contraste', 'Disimilitud', 'Homogeneidad', 'Energía', 'Correlación']
    return vector, nombres, es_hoja_valida, porcentaje_foliar

# 8. FUNCIÓN DE GENERACIÓN DE REPORTE TÉCNICO
def generar_reporte_html(imagen_pil, nombre_archivo, fecha_hora, diagnostico, resultados_dict, df_descriptores):
    buffered = BytesIO()
    img_thumb = imagen_pil.copy()
    img_thumb.thumbnail((420, 420))
    img_thumb.save(buffered, format="JPEG", quality=85)
    img_b64 = base64.b64encode(buffered.getvalue()).decode()

    filas_prob = "".join([f"<tr><td>{cat}</td><td><strong>{prob:.1f}%</strong></td></tr>" for cat, prob in resultados_dict.items()])
    filas_desc = "".join([f"<tr><td>{row['Descriptor']}</td><td>{row['Valor Obtenido']}</td></tr>" for _, row in df_descriptores.iterrows()])
    color_estado = "#16a34a" if "sana" in diagnostico.lower() else "#dc2626"

    return f"""<!DOCTYPE html>
    <html lang="es">
    <head>
        <meta charset="UTF-8">
        <title>Reporte de Diagnóstico Foliar - UNAD SIPROINT</title>
        <style>
            body {{ font-family: Arial, sans-serif; color: #1e293b; margin: 30px; line-height: 1.5; }}
            .header {{ border-bottom: 3px solid #003366; padding-bottom: 12px; margin-bottom: 20px; }}
            .header h1 {{ color: #003366; margin: 0; font-size: 20px; }}
            .header p {{ margin: 4px 0 0 0; color: #475569; font-size: 13px; }}
            .meta-box {{ background: #f8fafc; border: 1px solid #cbd5e1; padding: 12px 16px; border-radius: 6px; margin-bottom: 20px; font-size: 13px; }}
            .diag-box {{ border-left: 6px solid {color_estado}; background: #f1f5f9; padding: 14px 18px; margin-bottom: 20px; }}
            .diag-box h2 {{ margin: 0; color: {color_estado}; font-size: 22px; }}
            .grid {{ display: flex; gap: 24px; align-items: flex-start; margin-bottom: 20px; }}
            .img-container img {{ border: 1px solid #94a3b8; border-radius: 6px; max-width: 300px; }}
            table {{ width: 100%; border-collapse: collapse; font-size: 13px; margin-bottom: 18px; }}
            th, td {{ border: 1px solid #cbd5e1; padding: 8px 10px; text-align: left; }}
            th {{ background-color: #003366; color: #ffffff; }}
            .footer {{ margin-top: 30px; font-size: 11px; color: #64748b; border-top: 1px solid #cbd5e1; padding-top: 10px; text-align: center; }}
        </style>
    </head>
    <body>
        <div class="header">
            <h1>UNIVERSIDAD NACIONAL ABIERTA Y A DISTANCIA – UNAD</h1>
            <p>Semillero de Investigación SIPROINT “Smart Project for Life” | Ingeniería de Telecomunicaciones – CEAD Pamplona</p>
        </div>
        <div class="meta-box">
            <strong>Fecha y Hora de Evaluación:</strong> {fecha_hora}<br>
            <strong>Origen / Archivo Analizado:</strong> {nombre_archivo}<br>
            <strong>Modelo de Clasificación:</strong> K-Nearest Neighbors (KNN, k=5, Distancia Euclidiana, 11 Descriptores HSV + GLCM)
        </div>
        <div class="diag-box">
            <span style="font-size:12px; text-transform:uppercase; color:#475569; font-weight:bold;">Resultado del Diagnóstico Fitosanitario</span>
            <h2>{diagnostico}</h2>
        </div>
        <div class="grid">
            <div class="img-container">
                <p style="margin-top:0; font-weight:bold; font-size:13px;">Muestra Evaluada:</p>
                <img src="data:image/jpeg;base64,{img_b64}" alt="Imagen analizada">
            </div>
            <div style="flex: 1;">
                <p style="margin-top:0; font-weight:bold; font-size:13px;">Distribución de Concordancia por Categoría:</p>
                <table>
                    <thead><tr><th>Categoría Fitosanitaria</th><th>Nivel de Concordancia</th></tr></thead>
                    <tbody>{filas_prob}</tbody>
                </table>
            </div>
        </div>
        <p style="font-weight:bold; font-size:13px;">Vector de Características Extraído (Color HSV y Textura GLCM):</p>
        <table>
            <thead><tr><th>Descriptor Matemático</th><th>Valor Calculado</th></tr></thead>
            <tbody>{filas_desc}</tbody>
        </table>
        <div class="footer">
            Reporte generado automáticamente por el Prototipo Clasificador Foliar KNN (Pamplona, Norte de Santander).
        </div>
    </body>
    </html>"""

# 9. MÉTODO DE ADQUISICIÓN DE IMAGEN
tab_camara, tab_archivo = st.tabs(["📷 Tomar Foto con Cámara", "📁 Subir Imagen desde Galería / PC"])

imagen_fuente = None
nombre_origen = ""

with tab_camara:
    st.caption("Active su cámara, enfoque la hoja sobre el fondo blanco mate a 20 cm y presione el botón de captura.")
    foto_camara = st.camera_input("Capturar fotografía de la hoja de fresa")
    if foto_camara is not None:
        imagen_fuente = foto_camara
        nombre_origen = f"Captura_Camara_{datetime.now().strftime('%Y%m%d_%H%M%S')}.jpg"

with tab_archivo:
    archivo_subido = st.file_uploader("Seleccione una fotografía almacenada (.jpg, .jpeg, .png)", type=["jpg", "jpeg", "png"])
    if archivo_subido is not None and foto_camara is None:
        imagen_fuente = archivo_subido
        nombre_origen = archivo_subido.name

# 10. PROCESAMIENTO, DOBLE FILTRO DE RECHAZO Y CLASIFICACIÓN
if imagen_fuente is not None:
    imagen_pil = Image.open(imagen_fuente).convert('RGB')
    img_np = np.array(imagen_pil)
    fecha_actual = datetime.now().strftime("%Y-%m-%d %H:%M:%S")

    col1, col2 = st.columns([1, 1.2], gap="large")

    with col1:
        st.subheader("Imagen Evaluada")
        st.image(imagen_pil, use_container_width=True)
        st.caption(f"Origen: {nombre_origen} | Fecha: {fecha_actual}")

    with st.spinner("Analizando tejido foliar y ejecutando KNN..."):
        descriptores, nombres_desc, es_hoja_valida, pct_foliar = extraer_vector(img_np)
        vector_escalado = scaler.transform([descriptores])

        # Calcular distancia euclidiana promedio a los k vecinos más cercanos
        distancias, _ = modelo.kneighbors(vector_escalado)
        distancia_promedio = float(np.mean(distancias))

        todas_las_categorias = [
            ("Sana", "🟢"),
            ("Viruela", "🟣"),
            ("Antracnosis", "🟤"),
            ("Oídio", "⚪"),
            ("No reconocida / Dudosa", "❓")
        ]

        # DOBLE FILTRO DE RECHAZO:
        # 1) Si menos del 8% de la imagen corresponde a tejido foliar (ej. rostro, pared, objeto ajeno)
        # 2) O si la distancia en el espacio Z-score supera 3.2 (muestra atípica fuera del dataset)
        motivo_rechazo = ""
        if not es_hoja_valida:
            prediccion = "No reconocida / Dudosa"
            motivo_rechazo = f"No se detectó suficiente tejido foliar en la imagen (área vegetal: {pct_foliar:.1f}%, mínimo requerido: 8%)."
            resultados_ordenados = {cat: (100.0 if "no reconocida" in cat.lower() else 0.0) for cat, _ in todas_las_categorias}
        elif distancia_promedio > 3.2:
            prediccion = "No reconocida / Dudosa"
            motivo_rechazo = f"La imagen presenta características atípicas fuera del rango de entrenamiento (distancia euclidiana: {distancia_promedio:.2f})."
            resultados_ordenados = {cat: (100.0 if "no reconocida" in cat.lower() else 0.0) for cat, _ in todas_las_categorias}
        else:
            prediccion = modelo.predict(vector_escalado)[0]
            probabilidades = modelo.predict_proba(vector_escalado)[0]
            clases_modelo = list(modelo.classes_)
            dict_modelo = {cls: prob * 100 for cls, prob in zip(clases_modelo, probabilidades)}
            resultados_ordenados = {}
            for cat, _ in todas_las_categorias:
                prob_calc = 0.0
                for k, v in dict_modelo.items():
                    if cat.lower() in k.lower():
                        prob_calc = v
                        break
                resultados_ordenados[cat] = prob_calc

    with col2:
        color_borde = "#00f5d4" if "sana" in prediccion.lower() else ("#f59e0b" if "no reconocida" in prediccion.lower() else "#ff0054")
        st.markdown(f"""
            <div class="resultado-card" style="border-left: 6px solid {color_borde};">
                <div class="resultado-label">Diagnóstico Principal Emitido</div>
                <div class="resultado-valor" style="color: {color_borde};">{prediccion}</div>
            </div>
        """, unsafe_allow_html=True)

        if motivo_rechazo:
            st.warning(f"⚠️ **Motivo de rechazo:** {motivo_rechazo} Por favor enfoque directamente una hoja de fresa sobre fondo blanco.")

        st.subheader("Nivel de concordancia por categoría:")
        for cat, emoji in todas_las_categorias:
            prob_calculada = resultados_ordenados[cat]
            col_texto, col_valor = st.columns([3, 1])
            with col_texto:
                st.write(f"**{emoji} {cat}**")
                st.progress(int(min(max(prob_calculada, 0), 100)))
            with col_valor:
                st.write(f"`{prob_calculada:.1f}%`")

    st.divider()

    df_desc = pd.DataFrame({
        "Descriptor": nombres_desc,
        "Valor Obtenido": [round(val, 4) for val in descriptores]
    })

    with st.expander("Ver vector de características extraído (11 descriptores)"):
        st.dataframe(df_desc, use_container_width=True)
        st.caption(f"Área foliar detectada: {pct_foliar:.2f}% | Distancia euclidiana media (k=5): {distancia_promedio:.3f}")

    st.subheader("📄 Exportar Reporte de Diagnóstico")
    reporte_html = generar_reporte_html(
        imagen_pil=imagen_pil,
        nombre_archivo=nombre_origen,
        fecha_hora=fecha_actual,
        diagnostico=prediccion,
        resultados_dict=resultados_ordenados,
        df_descriptores=df_desc
    )
    nombre_salida = f"Reporte_Fresa_{datetime.now().strftime('%Y%m%d_%H%M%S')}.html"
    st.download_button(
        label="⬇️ Descargar Reporte Técnico (Imagen + Fecha + Resultado)",
        data=reporte_html.encode("utf-8"),
        file_name=nombre_salida,
        mime="text/html",
        type="primary",
        use_container_width=True
    )
