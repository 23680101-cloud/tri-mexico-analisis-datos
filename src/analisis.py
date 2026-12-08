"""Nucleo analitico del Proyecto Final INC-2505.

Todos los partidos son escenarios sinteticos creados para esta practica.
No representan actuaciones reales de la Seleccion Mexicana.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd
from scipy import stats
import statsmodels.api as sm
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score
from sklearn.preprocessing import StandardScaler

SEMILLA = 20261208
N_PARTIDOS = 180
VARIABLES_CLUSTER = [
    "posesion_pct", "tiros_a_puerta", "recuperaciones_altas",
    "precision_pases_pct", "xg_generado",
]
MEDICIONES = ["posesion_pct", "tiros_a_puerta", "recuperaciones_altas", "precision_pases_pct", "xg_generado"]


def generar_datos(n: int = N_PARTIDOS, semilla: int = SEMILLA) -> pd.DataFrame:
    """Genera escenarios hipoteticos balanceados, con incidencias controladas."""
    rng = np.random.default_rng(semilla)
    idpartido = np.arange(1, n + 1)
    estilo = np.array(["Presion alta" if i % 2 else "Bloque medio" for i in range(n)])
    rng.shuffle(estilo)
    est = (estilo == "Presion alta").astype(int)
    nivel_rival = rng.choice(["Accesible", "Intermedio", "Exigente"], n, p=[0.3, 0.42, 0.28])
    dificultad = np.select([nivel_rival == "Accesible", nivel_rival == "Intermedio"], [0, 1], default=2)
    sede = rng.choice(["Local", "Neutral", "Visitante"], n, p=[0.34, 0.38, 0.28])
    sede_bono = (sede == "Local").astype(int) - (sede == "Visitante").astype(int)
    ciclo = np.array(["Ciclo 1", "Ciclo 2", "Ciclo 3"] * (n // 3 + 1))[:n]
    rng.shuffle(ciclo)

    # Arquetipos latentes diseñados para producir patrones futbolisticos variados.
    escenario = rng.choice([0, 1, 2, 3], n, p=[0.27, 0.28, 0.23, 0.22])
    posesion_base = np.array([61, 50, 39, 48])
    recuperacion_base = np.array([7, 11, 5, 16])
    tiro_base = np.array([4, 6, 2, 8])
    pase_base = np.array([88, 79, 70, 75])

    posesion = np.clip(
        posesion_base[escenario] + 0.6 * est - 1.25 * dificultad + 1.2 * sede_bono
        + rng.normal(0, 3.5, n), 28, 73
    )
    recuperaciones = np.clip(np.round(
        recuperacion_base[escenario] + 1.35 * est - 0.4 * dificultad
        + rng.normal(0, 1.9, n)
    ), 1, 25).astype(float)
    tiros = np.clip(np.round(
        tiro_base[escenario] + 0.65 * est - 0.45 * dificultad
        + 0.15 * sede_bono + rng.normal(0, 1.15, n)
    ), 0, 13).astype(float)
    pases = np.clip(
        pase_base[escenario] - 1.0 * est - 0.7 * dificultad
        + rng.normal(0, 2.5, n), 55, 96
    )
    xg = np.clip(
        0.20 + 0.175 * tiros + 0.033 * recuperaciones
        + 0.010 * (posesion - 50) + 0.19 * est - 0.055 * dificultad
        + rng.normal(0, 0.30, n), 0.20, 3.70
    )
    xg_recibido = np.clip(0.72 + 0.28 * dificultad - 0.07 * est
                           - 0.10 * sede_bono + rng.normal(0, 0.22, n), 0.2, 2.6)
    goles_favor = rng.poisson(xg).astype(int)
    goles_contra = rng.poisson(xg_recibido).astype(int)
    puntos = np.where(goles_favor > goles_contra, 3,
                      np.where(goles_favor == goles_contra, 1, 0))

    df = pd.DataFrame({
        "partido_id": idpartido,
        "ciclo_simulado": ciclo,
        "nivel_rival": nivel_rival,
        "sede": sede,
        "estilo_juego": estilo,
        "posesion_pct": np.round(posesion, 2),
        "tiros_a_puerta": tiros,
        "recuperaciones_altas": recuperaciones,
        "precision_pases_pct": np.round(pases, 2),
        "xg_generado": np.round(xg, 3),
        "xg_recibido": np.round(xg_recibido, 3),
        "goles_favor": goles_favor,
        "goles_contra": goles_contra,
        "puntos": puntos,
        "incidencia_calidad": "Sin incidencia",
    })

    # Faltantes y extremos intencionales: calidad del dato, no partidos reales.
    problemas = {
        7: ("recuperaciones_altas", np.nan, "Faltante de presion"),
        24: ("recuperaciones_altas", np.nan, "Faltante de presion"),
        55: ("recuperaciones_altas", np.nan, "Faltante de presion"),
        91: ("recuperaciones_altas", np.nan, "Faltante de presion"),
        127: ("recuperaciones_altas", np.nan, "Faltante de presion"),
        169: ("recuperaciones_altas", np.nan, "Faltante de presion"),
        13: ("precision_pases_pct", np.nan, "Faltante de precision"),
        48: ("precision_pases_pct", np.nan, "Faltante de precision"),
        82: ("precision_pases_pct", np.nan, "Faltante de precision"),
        107: ("precision_pases_pct", np.nan, "Faltante de precision"),
        142: ("precision_pases_pct", np.nan, "Faltante de precision"),
        175: ("precision_pases_pct", np.nan, "Faltante de precision"),
        21: ("tiros_a_puerta", 21.0, "Registro extremo de tiros"),
        109: ("tiros_a_puerta", 26.0, "Registro extremo de tiros"),
        159: ("tiros_a_puerta", 23.0, "Registro extremo de tiros"),
        39: ("xg_generado", 6.9, "Registro extremo de xG"),
        118: ("xg_generado", 7.8, "Registro extremo de xG"),
        154: ("xg_generado", -1.3, "xG negativo imposible"),
        65: ("xg_generado", np.nan, "Faltante de xG"),
    }
    for idx, (col, val, desc) in problemas.items():
        if idx < n:
            df.loc[idx, col] = val
            df.loc[idx, "incidencia_calidad"] = desc
    df["tipo_dato"] = "SINTETICO / NO OFICIAL"
    return df


def tukey_limites(serie: pd.Series) -> tuple[float, float, float, float]:
    s = serie.dropna().astype(float)
    q1, q3 = s.quantile([0.25, 0.75]).values
    iqr = q3 - q1
    return float(q1), float(q3), float(q1 - 1.5 * iqr), float(q3 + 1.5 * iqr)


def preparar_datos(brutos: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Mediana, capping Tukey y caracteristicas z-score para KMeans."""
    datos = brutos.copy(deep=True)
    cambios = []
    datos.loc[datos["xg_generado"] < 0, "xg_generado"] = np.nan

    # Imputar cada variable con la mediana global (sin mirar estilo_juego).
    for col in MEDICIONES:
        med = float(datos[col].median())
        faltantes = datos[col].isna()
        for idx in datos.index[faltantes]:
            cambios.append({"partido_id": int(datos.loc[idx, "partido_id"]),
                            "variable": col, "operacion": "Imputacion mediana",
                            "antes": float(brutos.loc[idx, col]) if pd.notna(brutos.loc[idx, col]) else np.nan,
                            "despues": med})
        datos[col] = datos[col].fillna(med)

    # Winsorizacion con limites de Tukey; registrado por columna.
    limites = []
    for col in ["tiros_a_puerta", "recuperaciones_altas", "xg_generado"]:
        q1, q3, low, high = tukey_limites(datos[col])
        original = datos[col].copy()
        datos[col] = datos[col].clip(lower=max(0, low), upper=high)
        for idx in datos.index[original.ne(datos[col])]:
            cambios.append({"partido_id": int(datos.loc[idx, "partido_id"]),
                            "variable": col, "operacion": "Capping (Tukey)",
                            "antes": float(original.loc[idx]),
                            "despues": float(datos.loc[idx, col])})
        limites.append({"variable": col, "Q1": q1, "Q3": q3,
                        "limite_inferior": max(0, low), "limite_superior": high,
                        "atipicos_detectados": int(((original < low) | (original > high)).sum())})

    datos["tiros_a_puerta"] = datos["tiros_a_puerta"].round(2)
    datos["recuperaciones_altas"] = datos["recuperaciones_altas"].round(2)
    datos["xg_generado"] = datos["xg_generado"].round(3)
    scaler = StandardScaler()
    zscores = scaler.fit_transform(datos[VARIABLES_CLUSTER].astype(float))
    for i, col in enumerate(VARIABLES_CLUSTER):
        datos[f"z_{col}"] = zscores[:, i]
    return datos, pd.DataFrame(cambios), pd.DataFrame(limites)


def resumen_descriptivo(data: pd.DataFrame) -> pd.DataFrame:
    d = data[["xg_generado", "tiros_a_puerta", "recuperaciones_altas", "posesion_pct"]]
    result = pd.DataFrame({
        "variable": d.columns,
        "media": d.mean().to_numpy(),
        "mediana": d.median().to_numpy(),
        "desviacion_estandar": d.std(ddof=1).to_numpy(),
        "minimo": d.min().to_numpy(),
        "maximo": d.max().to_numpy(),
        "rango": (d.max() - d.min()).to_numpy(),
    })
    return result.round(3)


def prueba_t(data: pd.DataFrame) -> dict[str, Any]:
    a = data.loc[data["estilo_juego"] == "Bloque medio", "xg_generado"].dropna().astype(float)
    b = data.loc[data["estilo_juego"] == "Presion alta", "xg_generado"].dropna().astype(float)
    if len(a) < 3 or len(b) < 3:
        return {"valida": False, "motivo": "Se requieren al menos tres partidos por estilo."}
    n_a, n_b = len(a), len(b)
    s1, s2 = a.std(ddof=1), b.std(ddof=1)
    dfree = n_a + n_b - 2
    var_pooled = ((n_a - 1) * s1**2 + (n_b - 1) * s2**2) / dfree
    error = np.sqrt(var_pooled * (1 / n_a + 1 / n_b))
    dif = float(b.mean() - a.mean())
    limite = float(stats.t.ppf(0.975, dfree) * error)
    student = stats.ttest_ind(b, a, equal_var=True, alternative="two-sided")
    welch = stats.ttest_ind(b, a, equal_var=False, alternative="two-sided")
    levene = stats.levene(b, a, center="median")
    shapiro_b = stats.shapiro(b)
    shapiro_a = stats.shapiro(a)
    return {"valida": True, "n_a": n_a, "n_b": n_b,
            "media_a": float(a.mean()), "media_b": float(b.mean()),
            "diferencia": dif, "ic_inf": dif - limite, "ic_sup": dif + limite,
            "t": float(student.statistic), "p": float(student.pvalue), "gl": dfree,
            "p_welch": float(welch.pvalue), "p_levene": float(levene.pvalue),
            "p_shapiro_a": float(shapiro_a.pvalue), "p_shapiro_b": float(shapiro_b.pvalue),
            "cohen_d": dif / np.sqrt(var_pooled) if var_pooled > 0 else np.nan,
            "decision": "Rechazar H0" if student.pvalue < 0.05 else "No rechazar H0"}


def regresion_simple(data: pd.DataFrame) -> dict[str, Any]:
    d = data[["recuperaciones_altas", "xg_generado"]].dropna()
    if len(d) < 10 or d["recuperaciones_altas"].nunique() < 3:
        return {"valida": False, "motivo": "Datos insuficientes para regresion."}
    x, y = d["recuperaciones_altas"].astype(float), d["xg_generado"].astype(float)
    mod = sm.OLS(y, sm.add_constant(x)).fit()
    r, p_corr = stats.pearsonr(x, y)
    ci = mod.conf_int().loc["recuperaciones_altas"]
    return {"valida": True, "n": len(d), "modelo": mod, "intercepto": float(mod.params["const"]),
            "pendiente": float(mod.params["recuperaciones_altas"]),
            "r": float(r), "p_pearson": float(p_corr), "p_pendiente": float(mod.pvalues["recuperaciones_altas"]),
            "r2": float(mod.rsquared), "rmse": float(np.sqrt(np.mean(mod.resid**2))),
            "ci_pendiente_inf": float(ci.iloc[0]), "ci_pendiente_sup": float(ci.iloc[1]),
            "p_shapiro_resid": float(stats.shapiro(mod.resid).pvalue)}


def perfiles_segmentos(datos: pd.DataFrame) -> pd.DataFrame:
    perf = (datos.groupby("segmento_id")
            .agg(partidos=("partido_id", "count"), posesion=("posesion_pct", "mean"),
                 tiros=("tiros_a_puerta", "mean"), recuperaciones=("recuperaciones_altas", "mean"),
                 precision=("precision_pases_pct", "mean"), xg=("xg_generado", "mean"))
            .reset_index())
    med = datos[["posesion_pct", "tiros_a_puerta", "recuperaciones_altas", "xg_generado"]].mean()
    nombres, acciones = [], []
    for row in perf.itertuples(index=False):
        if row.xg > med["xg_generado"] + 0.25 and row.recuperaciones > med["recuperaciones_altas"] + 1.5:
            nombre = "Ataque intenso"
            accion = "Ensayar repliegue tras perdida y sostener la presion tras remate."
        elif row.posesion > med["posesion_pct"] + 5:
            nombre = "Control posicional"
            accion = "Entrenar rupturas y centros al segundo palo: transformar posesion en ocasiones."
        elif row.tiros < med["tiros_a_puerta"] - 1:
            nombre = "Produccion limitada"
            accion = "Aumentar movimientos entre lineas y conexiones con el delantero."
        elif row.recuperaciones > med["recuperaciones_altas"] + 2:
            nombre = "Recuperacion agresiva"
            accion = "Trabajar transicion de recuperacion a tiro en menos de diez segundos."
        elif row.xg > med["xg_generado"]:
            nombre = "Llegada productiva"
            accion = "Conservar automatismos de finalizacion, reducir la perdida en salida."
        else:
            nombre = "Equilibrio ajustable"
            accion = "Ajustar distancia entre lineas y alternar presion segun el rival."
        nombres.append(f"S{int(row.segmento_id)+1} · {nombre}")
        acciones.append(accion)
    perf["perfil"] = nombres
    perf["accion_tactica"] = acciones
    return perf


def segmentar_kmeans(datos: pd.DataFrame, k_manual: int | None = None) -> dict[str, Any]:
    """Selecciona k en 2..6 por mayor silueta; respeta k_manual solo en visualizaciones."""
    z = datos[[f"z_{col}" for col in VARIABLES_CLUSTER]].to_numpy()
    siluetas = []
    for k in range(2, 7):
        km = KMeans(n_clusters=k, random_state=SEMILLA, n_init=20)
        labels = km.fit_predict(z)
        score = float(silhouette_score(z, labels))
        siluetas.append({"k": k, "silueta": score})
    tabla = pd.DataFrame(siluetas)
    recomendado = int(tabla.loc[tabla["silueta"].idxmax(), "k"])
    k_usado = int(k_manual or recomendado)
    if not 2 <= k_usado <= 6:
        raise ValueError("k debe estar entre 2 y 6")
    km = KMeans(n_clusters=k_usado, random_state=SEMILLA, n_init=20)
    d = datos.copy()
    d["segmento_id"] = km.fit_predict(z)
    perf = perfiles_segmentos(d)
    dicc = perf.set_index("segmento_id")["perfil"].to_dict()
    d["segmento"] = d["segmento_id"].map(dicc)
    return {"datos": d, "k_recomendado": recomendado, "k_usado": k_usado,
            "siluetas": tabla, "perfiles": perf,
            "silueta_usada": float(tabla.loc[tabla.k == k_usado, "silueta"].iloc[0])}


def construir_estudio(n: int = N_PARTIDOS) -> dict[str, Any]:
    brutos = generar_datos(n=n)
    limpios, cambios, limites = preparar_datos(brutos)
    clusters = segmentar_kmeans(limpios)
    return {"brutos": brutos, "limpios": limpios, "cambios": cambios,
            "limites": limites, "clusters": clusters,
            "inferencia": prueba_t(limpios), "regresion": regresion_simple(limpios),
            "descriptiva": resumen_descriptivo(limpios)}
