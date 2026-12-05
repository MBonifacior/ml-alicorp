# -*- coding: utf-8 -*-
"""
Entrenamiento y empaquetado del Modelo ML - Caso Alicorp
Ejecutar: python entrenar_modelo.py
"""
import os
import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import confusion_matrix, precision_score, recall_score, roc_auc_score
from sklearn.model_selection import StratifiedKFold, cross_val_score, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
RUTA_EXCEL = os.path.join(BASE_DIR, "BD_Logistica_Alicorp.xlsx")
DIR_ARTEFACTOS = os.path.join(BASE_DIR, "artefactos")
RUTA_MODELO = os.path.join(DIR_ARTEFACTOS, "modelo_alicorp.joblib")

CATEG = ["Destino", "Nombre_Transportista", "Nombre_Almacen"]
NUM = [
    "Plazo_Comprometido",
    "Plazo_Estandar_Dias",
    "Dias_Espera",
    "Cantidad_Total",
    "N_Productos",
    "Mes",
    "Dia_Semana",
    "Semana",
]
PREDICTORAS = CATEG + NUM


def cargar_y_preparar_datos(ruta_excel: str) -> tuple[pd.DataFrame, pd.DataFrame]:
    hojas = pd.read_excel(ruta_excel, sheet_name=None)
    dist = hojas["Distribucion"]
    pedido = hojas["Pedido"]
    almacen = hojas["Almacen"]
    trans = hojas["Transportista"]
    detalle = hojas["Detalle_Pedido"]

    cant = (
        detalle.groupby("ID_Pedido")["Cantidad_Solicitada"]
        .agg(Cantidad_Total="sum", N_Productos="count")
        .reset_index()
    )

    df = (
        dist.merge(pedido, on="ID_Pedido")
        .merge(almacen, left_on="ID_Almacen_Origen", right_on="ID_Almacen")
        .merge(trans, on="ID_Transportista")
        .merge(cant, on="ID_Pedido")
    )

    # Variables derivadas conocidas al momento del despacho (sin data leakage)
    df["Plazo_Comprometido"] = (df["Fecha_Compromiso"] - df["Fecha_Despacho"]).dt.days
    df["Dias_Espera"] = (df["Fecha_Despacho"] - df["Fecha_Pedido"]).dt.days
    df["Mes"] = df["Fecha_Despacho"].dt.month
    df["Dia_Semana"] = df["Fecha_Despacho"].dt.dayofweek  # 0 = lunes
    df["Semana"] = df["Fecha_Despacho"].dt.isocalendar().week.astype(int)

    return df, almacen


def construir_preprocesador() -> ColumnTransformer:
    return ColumnTransformer(
        transformers=[
            ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), CATEG),
            ("num", StandardScaler(), NUM),
        ]
    )


def evaluar_modelos(X_train, X_test, y_train, y_test) -> list[dict]:
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

    candidatos = {
        "Línea base (azar)": Pipeline(
            [("prep", construir_preprocesador()), ("clf", DummyClassifier(strategy="most_frequent"))]
        ),
        "Regresión Logística": Pipeline(
            [
                ("prep", construir_preprocesador()),
                ("clf", LogisticRegression(max_iter=2000, class_weight="balanced", random_state=42)),
            ]
        ),
        "Random Forest": Pipeline(
            [
                ("prep", construir_preprocesador()),
                (
                    "clf",
                    RandomForestClassifier(
                        n_estimators=300,
                        min_samples_leaf=5,
                        class_weight="balanced",
                        random_state=42,
                    ),
                ),
            ]
        ),
    }

    reporte = []
    for nombre, pipe in candidatos.items():
        auc_cv = float(cross_val_score(pipe, X_train, y_train, cv=cv, scoring="roc_auc").mean())
        pipe.fit(X_train, y_train)
        proba_test = pipe.predict_proba(X_test)[:, 1]
        pred_test = (proba_test >= 0.5).astype(int)

        cm = confusion_matrix(y_test, pred_test)
        reporte.append(
            {
                "modelo": nombre,
                "auc_cv": round(auc_cv, 3),
                "auc_prueba": round(float(roc_auc_score(y_test, proba_test)), 3),
                "recall": round(float(recall_score(y_test, pred_test, zero_division=0)), 3),
                "precision": round(float(precision_score(y_test, pred_test, zero_division=0)), 3),
                "matriz_confusion": {
                    "tn": int(cm[0, 0]),
                    "fp": int(cm[0, 1]),
                    "fn": int(cm[1, 0]),
                    "tp": int(cm[1, 1]),
                },
            }
        )
    return reporte


def main():
    df, almacen = cargar_y_preparar_datos(RUTA_EXCEL)

    cerradas = df[df["Estado_Entrega"].isin(["A tiempo", "Retrasada"])].copy()
    cerradas["Retrasada"] = (cerradas["Estado_Entrega"] == "Retrasada").astype(int)

    X = cerradas[PREDICTORAS]
    y = cerradas["Retrasada"]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.25, stratify=y, random_state=42
    )

    metricas = evaluar_modelos(X_train, X_test, y_train, y_test)
    print("\n=== Evaluación comparativa (Split 75/25 + CV 5-fold) ===")
    print(pd.DataFrame(metricas)[["modelo", "auc_cv", "auc_prueba", "recall", "precision"]])

    # Reentrenar modelo final (Regresión Logística) con el 100% de entregas cerradas
    modelo_final = Pipeline(
        [
            ("prep", construir_preprocesador()),
            ("clf", LogisticRegression(max_iter=2000, class_weight="balanced", random_state=42)),
        ]
    )
    modelo_final.fit(X, y)

    # Calcular probabilidades sobre toda la BD y fijar umbrales de riesgo (terciles)
    df["Prob_Retraso"] = modelo_final.predict_proba(df[PREDICTORAS])[:, 1]
    umbral_medio, umbral_alto = np.quantile(df["Prob_Retraso"], [1 / 3, 2 / 3])

    def clasificar_riesgo(p: float) -> str:
        if p >= umbral_alto:
            return "Alto"
        if p >= umbral_medio:
            return "Medio"
        return "Bajo"

    df["Nivel_Riesgo"] = df["Prob_Retraso"].apply(clasificar_riesgo)

    # Exportar CSV compatible con Power BI
    salida_csv = df[
        [
            "ID_Distribucion",
            "ID_Pedido",
            "Fecha_Despacho",
            "Destino",
            "Nombre_Transportista",
            "Estado_Entrega",
            "Prob_Retraso",
            "Nivel_Riesgo",
        ]
    ].copy()
    salida_csv["Prob_Retraso"] = salida_csv["Prob_Retraso"].round(3)
    salida_csv.to_csv(os.path.join(BASE_DIR, "predicciones_riesgo.csv"), index=False, encoding="utf-8-sig")

    # Preparar snapshot de pedidos en tránsito para la API
    transito = df[df["Estado_Entrega"] == "En tránsito"].copy()
    en_transito_lista = [
        {
            "id_distribucion": str(r["ID_Distribucion"]),
            "id_pedido": str(r["ID_Pedido"]),
            "fecha_despacho": r["Fecha_Despacho"].strftime("%Y-%m-%d"),
            "destino": str(r["Destino"]),
            "transportista": str(r["Nombre_Transportista"]),
            "almacen": str(r["Nombre_Almacen"]),
            "probabilidad_retraso": round(float(r["Prob_Retraso"]) * 100, 1),
            "nivel_riesgo": str(r["Nivel_Riesgo"]),
        }
        for _, r in transito.sort_values("Prob_Retraso", ascending=False).iterrows()
    ]

    # Mapa automático Almacén -> Plazo estándar (para facilitar el frontend)
    mapa_plazo = (
        almacen.drop_duplicates("Nombre_Almacen")
        .set_index("Nombre_Almacen")["Plazo_Estandar_Dias"]
        .astype(int)
        .to_dict()
    )

    artefacto = {
        "version": "1.0.0",
        "modelo_seleccionado": "Regresión Logística",
        "modelo": modelo_final,
        "umbral_medio": float(umbral_medio),
        "umbral_alto": float(umbral_alto),
        "tasa_base_retraso": round(float(y.mean()) * 100, 1),
        "total_entrenamiento": int(len(cerradas)),
        "metricas": metricas,
        "opciones": {
            "destinos": sorted(df["Destino"].dropna().unique().tolist()),
            "transportistas": sorted(df["Nombre_Transportista"].dropna().unique().tolist()),
            "almacenes": sorted(df["Nombre_Almacen"].dropna().unique().tolist()),
            "plazo_por_almacen": mapa_plazo,
        },
        "en_transito": en_transito_lista,
    }

    os.makedirs(DIR_ARTEFACTOS, exist_ok=True)
    joblib.dump(artefacto, RUTA_MODELO)
    print(f"\nArtefacto guardado correctamente en: {RUTA_MODELO}")
    print(f"Umbrales de riesgo -> Medio: >= {umbral_medio:.3f} | Alto: >= {umbral_alto:.3f}")


if __name__ == "__main__":
    main()
