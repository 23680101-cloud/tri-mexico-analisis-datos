"""El Tri | Laboratorio Tactico - proyecto final INC-2505.

Iniciar: python -m streamlit run app.py
Datos sinteticos: ninguna cifra corresponde a partidos oficiales.
"""
from __future__ import annotations

import io
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from src.analisis import (
    construir_estudio, preparar_datos, segmentar_kmeans, prueba_t,
    regresion_simple, resumen_descriptivo, VARIABLES_CLUSTER,
)

st.set_page_config(
    page_title="El Tri | Laboratorio tactico", page_icon="⚽", layout="wide",
    initial_sidebar_state="expanded",
)

VERDE = "#147D52"
ROJO = "#CF4749"
AZUL = "#244460"
ORO = "#C6A05B"
COLORES = {"Presion alta": VERDE, "Bloque medio": ROJO}

st.markdown("""
<style>
.stApp { background: #F5F7F5; color: #17342B; }
.block-container { padding-top: 1.55rem; max-width: 1420px; }
[data-testid="stSidebar"] {background: #EAF1EC;}
[data-testid="stMetric"] {background: #FFFFFF; border: 1px solid #D8E5DC;
 border-radius: 13px; padding: 16px 16px 14px; box-shadow: 0 1px 5px #183c3010;}
[data-testid="stMetricLabel"] {color: #537167;}
.hero {padding: 27px 28px; background: linear-gradient(108deg,#103A2C 0%,#16774B 78%,#23895A 100%);
 color: white; border-radius: 19px; margin-bottom: 18px;}
.hero h1 {color:white; font-size:2.35rem; margin: 0 0 7px;letter-spacing:-.025em;}
.hero p {color:#E5F5E9; font-size: 1rem; margin:0;}
.eyebrow {font-size:.76rem; text-transform:uppercase; letter-spacing:.17em; color:#CDE8D7;margin-bottom:7px;}
.sectionhint {background:#fff; border-left:4px solid #147D52; padding:14px 18px;
 border-radius:4px 12px 12px 4px; margin:10px 0 20px;}
.disclaimer {background:#FFF8E9; border:1px solid #E8D29B;padding:10px 14px;
 border-radius:10px;color:#624D1B;margin:0 0 18px;}
.small-note {color:#597065; font-size:.88rem;}
</style>
""", unsafe_allow_html=True)


@st.cache_data(show_spinner=False)
def cargar_estudio():
    return construir_estudio()


estudio = cargar_estudio()
original = estudio["brutos"]
limpios = estudio["limpios"]
km_base = estudio["clusters"]

st.sidebar.title("⚽ Laboratorio del Tri")
st.sidebar.caption("Proyecto final INC-2505 · Seleccion Mexicana hipotetica")
st.sidebar.markdown("**Filtros de escenarios**")


def filtro(label, columna):
    opciones = sorted(limpios[columna].unique().tolist())
    return st.sidebar.multiselect(label, opciones, default=opciones)


estilos = filtro("Estilo tactico", "estilo_juego")
niveles = filtro("Exigencia del rival", "nivel_rival")
sedes = filtro("Sede simulada", "sede")
ciclos = filtro("Ciclo de simulacion", "ciclo_simulado")
mask = (limpios["estilo_juego"].isin(estilos) & limpios["nivel_rival"].isin(niveles)
        & limpios["sede"].isin(sedes) & limpios["ciclo_simulado"].isin(ciclos))
filtrado = limpios.loc[mask].copy()

def c_grafico(fig, alto=390):
    fig.update_layout(template="plotly_white", height=alto,
        font=dict(family="Arial", size=12, color="#263E35"),
        margin=dict(t=50, l=20, r=20, b=20),
        paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="#FFFFFF")
    st.plotly_chart(fig, width="stretch")

st.markdown("""
<div class="hero"><div class="eyebrow">Unidad 1-6 · Proyecto final de analisis de datos</div>
<h1>EL TRI <span style="color:#D8EFDB;">/ LABORATORIO TÁCTICO</span></h1>
<p>¿Qué estilo de juego genera mejores oportunidades y cómo preparar cada tipo de partido?</p>
</div>
<div class="disclaimer">⚠️ <b>Simulación académica.</b> Los 180 partidos fueron creados por código con una semilla fija.
<b>No son partidos, estadísticas ni pronósticos reales de la Selección Mexicana.</b></div>
""", unsafe_allow_html=True)

if filtrado.empty:
    st.warning("No hay escenarios con la combinacion de filtros seleccionada. Vuelve a elegir al menos una opcion en cada filtro.")
    st.stop()

inf_actual = prueba_t(filtrado)
media_p = float(filtrado["xg_generado"].mean())
resumen = filtrado.groupby("estilo_juego")["xg_generado"].mean()
col1, col2, col3, col4 = st.columns(4)
col1.metric("Escenarios visibles", f"{len(filtrado)} / {len(limpios)}")
col2.metric("xG por partido", f"{media_p:.2f}", help="Goles esperados simulados, no una metrica oficial.")
col3.metric("Media · presion alta", f"{resumen.get('Presion alta', float('nan')):.2f}" if "Presion alta" in resumen else "—")
col4.metric("Media · bloque medio", f"{resumen.get('Bloque medio', float('nan')):.2f}" if "Bloque medio" in resumen else "—")

pestanas = st.tabs(["Visión ejecutiva", "U1 · Contexto", "U2 · Exploración", "U3 · Limpieza",
                    "U4 · Inferencia", "U5 · K-means", "Decisiones y descargas"])

with pestanas[0]:
    st.subheader("De la telemetría a una decisión táctica")
    st.markdown("<div class='sectionhint'>Nuestro problema es <b>elegir qué situaciones ensayar</b> antes de un partido: comparar producción ofensiva entre estilos y reconocer perfiles de partido que necesiten tareas distintas.</div>", unsafe_allow_html=True)
    ca, cb = st.columns([1.05, 1])
    with ca:
        grupos = filtrado.groupby("estilo_juego", as_index=False).agg(
            xg=("xg_generado", "mean"), partidos=("partido_id", "size"))
        fig = px.bar(grupos, x="estilo_juego", y="xg", color="estilo_juego",
                     text="xg", color_discrete_map=COLORES,
                     title="Producción ofensiva media por estilo",
                     labels={"estilo_juego": "Estilo de juego", "xg": "xG medio"})
        fig.update_traces(texttemplate="%{text:.2f}", textposition="outside")
        fig.update_layout(showlegend=False)
        c_grafico(fig)
    with cb:
        fig = px.box(filtrado, x="nivel_rival", y="xg_generado", color="estilo_juego",
                     color_discrete_map=COLORES, points="outliers",
                     title="Distribución según dificultad del rival",
                     labels={"nivel_rival": "Nivel de rival", "xg_generado": "xG por partido", "estilo_juego": "Estilo"})
        c_grafico(fig)
    if inf_actual.get("valida"):
        txt = (f"En el filtro actual, presión alta tiene una diferencia de "
               f"{inf_actual['diferencia']:+.2f} xG frente a bloque medio "
               f"(p = {inf_actual['p']:.4g}; IC 95 % [{inf_actual['ic_inf']:+.2f}, "
               f"{inf_actual['ic_sup']:+.2f}]).")
        st.info(txt)
    else:
        st.info("Selecciona ambos estilos en el filtro lateral para comparar sus medias.")
    st.markdown("**Recorrido:** U1 genera los escenarios → U2 describe → U3 corrige → U4 contrasta → U5 segmenta → U6 recomienda.")

with pestanas[1]:
    st.subheader("U1 · Situación propia, fuente y privacidad")
    st.markdown("""**Pregunta de decisión:** ¿es conveniente ensayar más situaciones de presión alta para crear ocasiones,
    y qué tipo de escenarios requiere un plan diferente?

    **Fuente:** dataset generado por el archivo `src/analisis.py`, no extraído de internet. Cada fila representa
    un escenario de partido ficticio de la Selección Mexicana. Se modelan rival, sede, posesión, tiros, recuperaciones,
    precisión de pases y goles esperados (xG). La semilla fija permite repetir el análisis.

    **Ética:** no se almacenan datos personales, nombres de jugadores ni resultados oficiales.
    El riesgo principal es presentar cifras sintéticas como si fueran partidos reales. Para evitarlo,
    las descargas y las gráficas se identifican como simulación.""")
    dic = pd.DataFrame([
        ["partido_id", "Entero", "Identificador de escenario", "Generado"],
        ["ciclo_simulado / nivel_rival / sede", "Categorico", "Contexto hipotetico", "Generado"],
        ["estilo_juego", "Categorico", "Presion alta o bloque medio", "Generado"],
        ["posesion_pct / precision_pases_pct", "Decimal", "Indicadores porcentuales", "Modelo propio"],
        ["tiros_a_puerta / recuperaciones_altas", "Numerico", "Volumen ofensivo", "Modelo propio"],
        ["xg_generado", "Decimal", "Goles esperados hipoteticos", "Modelo propio"],
        ["goles_favor / goles_contra / puntos", "Entero", "Marcador hipotetico", "Simulacion Poisson"],
    ], columns=["Campo", "Tipo", "Significado", "Origen"])
    st.dataframe(dic, hide_index=True, width="stretch")
    st.caption("Los datos originales contienen incidencias de calidad deliberadas para practicar su correccion. No deben confundirse con errores de fuentes deportivas reales.")
    st.dataframe(original.head(12), width="stretch", hide_index=True)

with pestanas[2]:
    st.subheader("U2 · Estadística descriptiva y exploración")
    st.markdown("Se calculan **media, mediana, desviación estándar y rango**; el histograma muestra frecuencias y el diagrama de caja permite comparar grupos. Para detectar valores atípicos aplicamos los límites de **Tukey (1.5 × IQR)**.")
    variable = st.selectbox("Variable para analizar", ["xg_generado", "tiros_a_puerta", "recuperaciones_altas", "posesion_pct"],
                            format_func=lambda s: {"xg_generado":"Goles esperados (xG)", "tiros_a_puerta":"Tiros a puerta",
                                                   "recuperaciones_altas":"Recuperaciones altas", "posesion_pct":"Posesion (%)"}[s])
    datos_estad = resumen_descriptivo(filtrado)
    st.dataframe(datos_estad, hide_index=True, width="stretch")
    left, right = st.columns(2)
    with left:
        fig = px.histogram(filtrado, x=variable, color="estilo_juego", nbins=22,
                           barmode="overlay", opacity=0.72, color_discrete_map=COLORES,
                           title="Histograma de la variable seleccionada")
        c_grafico(fig)
    with right:
        fig = px.box(filtrado, x="estilo_juego", y=variable, color="estilo_juego",
                     points="outliers", color_discrete_map=COLORES,
                     title="Caja por estilo: mediana y cuartiles")
        fig.update_layout(showlegend=False)
        c_grafico(fig)
    st.markdown("**Distribución por subgrupos (comparación accionable)**")
    comp = (filtrado.groupby(["nivel_rival", "estilo_juego"])
            .agg(partidos=("partido_id", "size"), media_xg=("xg_generado", "mean"),
                 media_tiros=("tiros_a_puerta", "mean")).reset_index())
    st.dataframe(comp.round(2), hide_index=True, width="stretch")
    st.caption("Aplicación: identifica en qué nivel de rival la producción ofensiva es menor para priorizar entrenamientos de finalización.")
    st.markdown("**Límites de Tukey usados para revisar registros antes de modelar**")
    st.dataframe(estudio["limites"].round(3), hide_index=True, width="stretch")

with pestanas[3]:
    st.subheader("U3 · Preparación y limpieza reproducible")
    st.markdown("""El dataset de origen contiene **faltantes intencionales** y unos cuantos registros extremos.
    Se aplicaron tres técnicas: **imputación por mediana** para conservar filas sin usar información del estilo,
    **capping con límites de Tukey** para limitar extremos y **estandarización z-score** para que K-means no dependa de las unidades.""")
    a,b,c = st.columns(3)
    a.metric("Registros intervenidos", int(estudio["cambios"].partido_id.nunique()))
    b.metric("Imputaciones", int((estudio["cambios"].operacion=="Imputacion mediana").sum()))
    c.metric("Valores limitados (Tukey)", int((estudio["cambios"].operacion=="Capping (Tukey)").sum()))
    variable_antes = st.selectbox("Comparar antes y después", ["xg_generado", "tiros_a_puerta", "recuperaciones_altas"])
    dcomp = pd.DataFrame({"Original (sintetico)": original[variable_antes],
                          "Preparado": limpios[variable_antes]}).melt(var_name="Estado",value_name=variable_antes)
    fig = px.box(dcomp, x="Estado", y=variable_antes, color="Estado", points="outliers",
                 color_discrete_map={"Original (sintetico)":ROJO,"Preparado":VERDE},
                 title=f"Efecto de la limpieza: {variable_antes}")
    fig.update_layout(showlegend=False)
    c_grafico(fig, 370)
    pre = original[variable_antes]
    pos = limpios[variable_antes]
    comparativa = pd.DataFrame({"Estado":["Antes", "Después"],
            "Registros válidos":[pre.count(), pos.count()],
            "Media":[pre.mean(), pos.mean()],
            "Desv. estándar":[pre.std(), pos.std()],
            "Máximo":[pre.max(), pos.max()]})
    st.dataframe(comparativa.round(3),hide_index=True,width="stretch")
    # Medir el impacto sobre las conclusiones, no solo sobre la distribucion.
    t_raw, t_clean = prueba_t(original), estudio["inferencia"]
    reg_raw, reg_clean = regresion_simple(original), estudio["regresion"]
    st.markdown("**Impacto en la inferencia (mismo problema antes/después)**")
    impacto = pd.DataFrame([
        ["Diferencia xG (presión - bloque)", t_raw["diferencia"], t_clean["diferencia"]],
        ["p de Student bilateral", t_raw["p"], t_clean["p"]],
        ["Pearson r (recuperaciones vs xG)", reg_raw["r"], reg_clean["r"]],
        ["R² de regresión simple", reg_raw["r2"], reg_clean["r2"]],
    ], columns=["Indicador", "Antes", "Después"])
    st.dataframe(impacto.round(5), hide_index=True, width="stretch")
    st.markdown("**Comprobación de z-score utilizado para K-means**")
    z_tabla = pd.DataFrame({
        "Variable": VARIABLES_CLUSTER,
        "Media de z": [limpios[f"z_{col}"].mean() for col in VARIABLES_CLUSTER],
        "Desv. estándar de z (ddof=0)": [limpios[f"z_{col}"].std(ddof=0) for col in VARIABLES_CLUSTER],
    })
    st.dataframe(z_tabla.round(3), hide_index=True, width="stretch")
    st.markdown("**Bitácora de transformaciones**")
    st.dataframe(estudio["cambios"].round(3), hide_index=True, width="stretch")
    st.caption("El z-score es (valor - media) / desviacion; se usa únicamente como entrada de K-means, no para interpretar xG.")

with pestanas[4]:
    st.subheader("U4 · Hipótesis, intervalo de confianza y regresión")
    st.markdown("""**Hipótesis principal (bilateral, alfa = 0.05):**

    - H₀: la media de xG con presión alta es igual a la media con bloque medio.
    - H₁: las medias son diferentes.

    La prueba principal es una **t de Student para muestras independientes** con un intervalo de confianza del 95 % para la diferencia de medias (**Presión alta − Bloque medio**).""")
    if inf_actual.get("valida"):
        c1,c2,c3,c4 = st.columns(4)
        c1.metric("t de Student",f"{inf_actual['t']:.3f}")
        c2.metric("p bilateral",f"{inf_actual['p']:.3g}")
        c3.metric("Diferencia (xG)",f"{inf_actual['diferencia']:+.3f}")
        c4.metric("Cohen d",f"{inf_actual['cohen_d']:.2f}")
        st.markdown(f"**IC del 95 %:** [{inf_actual['ic_inf']:+.3f}, {inf_actual['ic_sup']:+.3f}] xG.  **Decisión:** {inf_actual['decision']}.")
        st.markdown("**Verificación de supuestos y contraste de sensibilidad**")
        verific = pd.DataFrame([
            ["Normalidad Shapiro · bloque medio",inf_actual['p_shapiro_a'],"p < 0.05 indica desviación de normalidad"],
            ["Normalidad Shapiro · presión alta",inf_actual['p_shapiro_b'],"p < 0.05 indica desviación de normalidad"],
            ["Homogeneidad Levene",inf_actual['p_levene'],"p < 0.05 cuestiona varianzas iguales"],
            ["Prueba Welch (robustez)",inf_actual['p_welch'],"Contraste con varianzas no supuestas iguales"],
        ], columns=["Diagnóstico", "Valor p", "Interpretación"])
        st.dataframe(verific, hide_index=True, width="stretch")
        if inf_actual["p_shapiro_a"] < .05 or inf_actual["p_shapiro_b"] < .05:
            st.warning("Al menos un grupo se aparta de la normalidad (Shapiro p < 0.05). Con tamaños amplios, la prueba t suele ser razonablemente robusta, pero el resultado debe interpretarse con cautela.")
        st.caption("Estos escenarios no son un experimento real ni asignan estilos aleatoriamente en partidos observados; una diferencia estadística no demuestra causalidad.")
    else:
        st.warning(inf_actual["motivo"])

    st.markdown("---")
    st.markdown("**Regresión lineal simple:** ¿se asocian las recuperaciones altas con los goles esperados?")
    reg = regresion_simple(filtrado)
    if reg.get("valida"):
        ca,cb,cc = st.columns(3)
        ca.metric("Pearson r", f"{reg['r']:.3f}")
        cb.metric("R² en muestra", f"{reg['r2']:.1%}")
        cc.metric("Pendiente", f"{reg['pendiente']:+.3f} xG/rec.")
        st.markdown(f"Recta estimada: **xG = {reg['intercepto']:.3f} + {reg['pendiente']:.3f} × recuperaciones altas**. "
                    f"IC 95 % pendiente: [{reg['ci_pendiente_inf']:.3f}, {reg['ci_pendiente_sup']:.3f}].")
        fig = px.scatter(filtrado,x="recuperaciones_altas", y="xg_generado",
                         color="estilo_juego",color_discrete_map=COLORES,
                         title="Recuperaciones altas vs. xG · correlación y ajuste OLS",
                         labels={"recuperaciones_altas":"Recuperaciones altas", "xg_generado":"xG", "estilo_juego":"Estilo"})
        xs = np.linspace(filtrado["recuperaciones_altas"].min(), filtrado["recuperaciones_altas"].max(), 90)
        exog = pd.DataFrame({"const":np.ones(len(xs)),"recuperaciones_altas":xs})
        pred = reg["modelo"].get_prediction(exog).summary_frame(alpha=0.05)
        fig.add_trace(go.Scatter(x=np.r_[xs,xs[::-1]],
               y=np.r_[pred["mean_ci_upper"].to_numpy(),pred["mean_ci_lower"].to_numpy()[::-1]],
               fill="toself",line=dict(color="rgba(20,125,82,0)"),fillcolor="rgba(20,125,82,0.13)",
               name="IC 95 % media"))
        fig.add_trace(go.Scatter(x=xs,y=pred["mean"],mode="lines",line=dict(color=AZUL,width=3),name="OLS"))
        c_grafico(fig,440)
        st.caption(f"p Pearson = {reg['p_pearson']:.3g}; p pendiente = {reg['p_pendiente']:.3g}. Relacion estadistica, no impacto causal; R² calculado en la misma muestra.")
    else:
        st.warning(reg["motivo"])

with pestanas[5]:
    st.subheader("U5 · Segmentación inteligente K-means")
    st.markdown("Se estandarizaron cinco variables (posesión, tiros, recuperaciones, precisión y xG). "
                "Se probaron **k = 2, 3, 4, 5, 6** y se eligió el mayor coeficiente de silueta del **dataset completo preparado**.")
    sl = km_base["siluetas"].copy()
    recomendado = km_base["k_recomendado"]
    c1,c2 = st.columns([1.05,1])
    with c1:
        fig = px.line(sl,x="k",y="silueta",markers=True,
                      title=f"Selección de k por silueta (mejor: k = {recomendado})")
        fig.update_traces(line_color=VERDE,marker_size=11)
        fig.update_xaxes(dtick=1)
        c_grafico(fig,340)
    with c2:
        k = st.select_slider("Explorar otro número de grupos (sin alterar el recomendado)", options=[2,3,4,5,6],value=recomendado)
        st.metric("k recomendado",recomendado)
        st.metric("Silueta de ese k", f"{float(sl.loc[sl.k==k,'silueta'].iloc[0]):.3f}")
        st.info("Seleccionar otro k sirve para comparar, pero el recomendado se seleccionó exclusivamente por silueta.")
    seg = km_base if k == recomendado else segmentar_kmeans(limpios,k_manual=k)
    sel = seg["datos"].loc[mask].copy()
    fig = px.scatter(sel,x="posesion_pct",y="recuperaciones_altas",color="segmento",
                     size="xg_generado",hover_data=["partido_id","tiros_a_puerta","nivel_rival"],
                     title="Mapa de estilos: posesión vs. recuperaciones · tamaño = xG",
                     labels={"posesion_pct":"Posesión (%)", "recuperaciones_altas":"Recuperaciones altas", "segmento":"Perfil"})
    c_grafico(fig,440)
    st.markdown("**Perfiles y plan de acción diferenciado**")
    perfil = seg["perfiles"].copy()
    st.dataframe(perfil[["perfil","partidos","posesion","tiros","recuperaciones","xg","accion_tactica"]].round(2),
                 hide_index=True,width="stretch")
    st.caption("Los perfiles se calculan sobre los 180 escenarios completos; el filtro lateral solo cambia los puntos visibles. Son tipos descriptivos, no una clasificación de partidos reales.")

with pestanas[6]:
    st.subheader("U6 · Recomendaciones para el cuerpo técnico")
    st.markdown("<div class='sectionhint'><b>Decisión respaldada, no pronóstico:</b> estos datos simulados permiten ensayar preguntas tácticas antes de medir partidos verdaderos. No bastan por sí solos para fijar alineaciones o atribuir ventajas causales.</div>", unsafe_allow_html=True)
    if estudio["inferencia"]["valida"] and estudio["inferencia"]["p"] < .05:
        st.success("En la simulación completa existe evidencia estadística de mayor xG medio para presión alta. Se recomienda diseñar una prueba de campo controlada antes de trasladarlo a la selección real.")
    else:
        st.info("No hay evidencia suficiente de una diferencia entre estilos en los escenarios completos.")
    st.markdown("**Acciones personalizadas por segmento (k seleccionado por silueta)**")
    for r in km_base["perfiles"].itertuples(index=False):
        with st.container(border=True):
            st.markdown(f"**{r.perfil}** — {r.partidos} escenarios | {r.xg:.2f} xG medio")
            st.write(r.accion_tactica)
    st.markdown("**Cómo validaría esta idea con datos reales**")
    st.write("Registrar partidos oficiales con criterios homogéneos, comparar rivales equivalentes, documentar lesiones y sede, controlar factores de confusión y validar el modelo fuera de la muestra.")
    st.markdown("**Descarga los datos del proyecto**")
    a,b,c=st.columns(3)
    a.download_button("⬇ Dataset original CSV",original.to_csv(index=False).encode("utf-8-sig"),
                      file_name="mexico_escenarios_originales.csv",mime="text/csv",width="stretch")
    b.download_button("⬇ Dataset limpio CSV",limpios.to_csv(index=False).encode("utf-8-sig"),
                      file_name="mexico_escenarios_limpios.csv",mime="text/csv",width="stretch")
    c.download_button("⬇ Segmentos CSV",km_base["datos"].to_csv(index=False).encode("utf-8-sig"),
                      file_name="mexico_segmentos_kmeans.csv",mime="text/csv",width="stretch")
    st.markdown("**Transparencia y reproducibilidad**")
    st.code("python exportar_resultados.py\npython -m streamlit run app.py",language="bash")
    st.caption("Semilla 20261208 · simulación original de 180 escenarios · Python, NumPy, Pandas, SciPy, statsmodels, scikit-learn, Streamlit y Plotly.")

st.sidebar.markdown("---")
st.sidebar.info("Los filtros modifican las comparaciones visibles. Para K-means el k recomendado se calcula siempre sobre los 180 escenarios originales preparados.")
st.sidebar.caption("Simulacion academica, no estadisticas oficiales de la FMF ni de FIFA.")
