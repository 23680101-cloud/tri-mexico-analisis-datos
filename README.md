# ⚽ EL TRI / LABORATORIO TÁCTICO

**Proyecto final INC-2505 | Análisis y Exploración de Datos**  
**Alumno:** Eduardo Tenango Cherón · **No. control:** 23680101  
**Instituto Tecnológico de Cuautla · Ingeniería en Sistemas Computacionales**

> **AVISO:** Todos los registros son **sintéticos**. Los 180 escenarios son creados por código y **NO** representan partidos, resultados ni estadísticas oficiales de la Selección Mexicana. No se usaron datos personales de futbolistas.

## 1. Pregunta de decisión

¿Qué estilo táctico (presión alta o bloque medio) se asocia con mayor generación de goles esperados, y qué acciones conviene entrenar para cada tipo de partido simulado?

El proyecto no pretende pronosticar partidos reales. Es una demostración reproducible de los seis contenidos del programa.

## 2. Cobertura de la rúbrica (100 puntos)

| Unidad | Peso real | Evidencia incluida para nivel «Completo» |
|---|---:|---|
| U1: Problema, datos, ética | 10 | Escenario original, diccionario de datos, generador con semilla, advertencia y protocolo de uso |
| U2: Descriptiva | 10 | Media, mediana, desviación, rango, histogramas, caja, IQR y comparación por rivales |
| U3: Limpieza | 15 | Mediana, capping Tukey, z-score, bitácora por registro y antes/después |
| U4: Inferencia | 10 | H0/H1, t Student, IC95 %, Welch, Levene, Shapiro, regresión simple y Pearson |
| U5: K-means | 15 | k=2..6, silueta, perfiles nominados, acciones diferentes y control de k exploratorio |
| U6: Streamlit | 40 | Filtros, 7 secciones, narración, indicadores, gráficos, descargas y código para Cloud |

La rúbrica está incluida en `RUBRICA_COBERTURA.md`. No se puede garantizar una calificación: la evaluación depende de demostrar el código, explicar los análisis y tener una URL pública funcional.

## 3. Ejecutar en Windows (CMD normal)

Descarga y **extrae** el ZIP a una carpeta. En el Explorador de Windows, abre la carpeta que contiene `app.py` y escribe `cmd` en la barra de dirección. Luego ejecuta en esa ventana:

```cmd
python --version
python -m venv .venv
.venv\Scripts\activate
python -m pip install -r requirements.txt
python pruebas.py
python exportar_resultados.py
python -m streamlit run app.py
```

Se abrirá el dashboard normalmente en `http://localhost:8501`. Si se abre el navegador y aparecen las siete secciones, ya funciona localmente. Deja CMD abierto mientras la aplicación esté en uso.

La ejecución de `exportar_resultados.py` creará la carpeta `salidas/` con:

- Dataset original y limpio, segmentos y perfiles en CSV.
- Bitácora de imputaciones y capping, límites Tukey, tabla de silueta.
- Seis gráficos PNG y un panel de evidencia.
- Resultados numéricos `.log` e informe técnico PDF.
- Base persistente `futbol_mexico_simulado.duckdb` si DuckDB está instalado (en el entorno normal de Windows lo instala `requirements.txt`).

## 4. Publicación en Streamlit Community Cloud

1. En GitHub crea un repositorio público, por ejemplo `tri-laboratorio-tactico`.
2. Sube **los archivos de la carpeta del proyecto** a la raíz del repositorio: `app.py`, `requirements.txt`, `src/`, `assets/` y `.streamlit/` (los demás archivos son documentación/evidencia opcionales). No subas `.venv`.
3. En `https://share.streamlit.io/` elige **Deploy an app**.
4. Completa `Repository`: `TU_USUARIO/tri-laboratorio-tactico`, `Branch`: `main`, `Main file path`: `app.py`.
5. Pulsa **Deploy**. Prueba los filtros, los gráficos, las descargas y la carga inicial desde una ventana de incógnito.
6. Copia la URL que Streamlit **realmente** te entregue; no consideres `localhost:8501` como enlace de entrega.

**URL pública:** *pendiente de publicación por parte del estudiante*. No se incluye un enlace inventado.

Documentación de despliegue: https://docs.streamlit.io/deploy/streamlit-community-cloud/deploy-your-app/deploy

## 5. Estructura

```text
Proyecto_Final_TriMexico/
├── app.py                      # Dashboard interactivo
├── src/analisis.py             # Generación y seis técnicas
├── exportar_resultados.py      # Evidencia, PDF, imágenes, SQL
├── pruebas.py                  # Verificaciones automáticas
├── requirements.txt
├── .streamlit/config.toml
├── assets/                     # Logos institucionales
├── RUBRICA_COBERTURA.md
├── GUIA_EXPOSICION.md
├── salidas/                     # Evidencias generadas
└── README.md
```

## 6. Metodología estadística y limitaciones

Los estilos se distribuyen de manera balanceada en escenarios sintéticos diseñados con un modelo. La variable de respuesta es `xg_generado`, que representa una medida *hipotética* de calidad ofensiva y no un xG derivado de eventos oficiales.

En U4 se contrasta una t independiente bilateral (α = 0.05) y se verifica normalidad con Shapiro-Wilk y homogeneidad con Levene. También se informa la prueba de Welch como sensibilidad. Las observaciones no son un estudio causal: no debe inferirse que una estrategia real produce esos resultados.

La regresión lineal simple ajusta **xG vs recuperaciones altas**, con Pearson r, intervalo del coeficiente y R² de entrenamiento, no prueba generalización fuera de muestra. La segmentación usa cinco variables escaladas z-score; la elección de k se realiza sobre el dataset preparado completo, no sobre un subconjunto filtrado.

## 7. Referencias metodológicas

- SciPy, prueba t: https://docs.scipy.org/doc/scipy/reference/generated/scipy.stats.ttest_ind.html
- scikit-learn, silueta: https://scikit-learn.org/stable/modules/generated/sklearn.metrics.silhouette_score.html
- Streamlit Community Cloud: https://docs.streamlit.io/deploy/streamlit-community-cloud
- DuckDB: https://duckdb.org/docs/

**Fuente de datos:** `src/analisis.py`, generador propio con semilla 20261208, sin consumo de APIs externas.
