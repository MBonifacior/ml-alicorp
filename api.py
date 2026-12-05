# -*- coding: utf-8 -*-
"""
API REST del Modelo ML - Caso Alicorp
Ejecutar localmente: uvicorn api:app --reload
Documentación interactiva: http://127.0.0.1:8000/docs
"""
import os
from datetime import date
from typing import Optional

import joblib
import pandas as pd
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field, model_validator

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
RUTA_MODELO = os.path.join(BASE_DIR, "artefactos", "modelo_alicorp.joblib")

artefacto = joblib.load(RUTA_MODELO)
modelo = artefacto["modelo"]

app = FastAPI(
    title="API ML Riesgo de Retraso - Alicorp S.A.A.",
    version=artefacto["version"],
    description="Predicción supervisada de riesgo de retraso logístico al momento del despacho.",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],  # Cuando tu compañero tenga el dominio final, pueden restringirlo aquí
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

NOMBRES_LEGIBLES = {
    "Destino": "Destino",
    "Nombre_Transportista": "Transportista",
    "Nombre_Almacen": "Almacén de origen",
    "Plazo_Comprometido": "Plazo comprometido (días)",
    "Plazo_Estandar_Dias": "Plazo estándar del almacén",
    "Dias_Espera": "Días de espera antes del despacho",
    "Cantidad_Total": "Cantidad total solicitada",
    "N_Productos": "Cantidad de productos distintos",
    "Mes": "Mes de despacho",
    "Dia_Semana": "Día de la semana",
    "Semana": "Semana del año",
}


class PedidoInput(BaseModel):
    destino: str = Field(..., examples=["Lima"])
    nombre_transportista: str = Field(..., examples=["Flota Pacífico"])
    nombre_almacen: str = Field(..., examples=["Almacén Lima"])
    cantidad_total: int = Field(..., gt=0, examples=[120])
    n_productos: int = Field(..., gt=0, examples=[4])
    fecha_pedido: date = Field(..., examples=["2026-10-15"])
    fecha_despacho: date = Field(..., examples=["2026-10-17"])
    fecha_compromiso: date = Field(..., examples=["2026-10-21"])
    plazo_estandar_dias: Optional[int] = Field(
        default=None,
        gt=0,
        description="Opcional: si se omite, se usa el plazo estándar registrado del almacén.",
    )

    @model_validator(mode="after")
    def validar_fechas(self):
        if self.fecha_despacho < self.fecha_pedido:
            raise ValueError("fecha_despacho no puede ser anterior a fecha_pedido.")
        if self.fecha_compromiso < self.fecha_despacho:
            raise ValueError("fecha_compromiso no puede ser anterior a fecha_despacho.")
        return self


def formatear_factor(nombre_tecnico: str) -> str:
    if nombre_tecnico.startswith("cat__"):
        limpio = nombre_tecnico.replace("cat__", "")
        for prefijo, etiqueta in NOMBRES_LEGIBLES.items():
            if limpio.startswith(f"{prefijo}_"):
                valor = limpio[len(prefijo) + 1 :]
                return f"{etiqueta}: {valor}"
        return limpio
    limpio = nombre_tecnico.replace("num__", "")
    return NOMBRES_LEGIBLES.get(limpio, limpio)


def explicar_prediccion(fila: pd.DataFrame, top_n: int = 3) -> list[dict]:
    prep = modelo.named_steps["prep"]
    clf = modelo.named_steps["clf"]

    x_trans = prep.transform(fila)[0]
    nombres = prep.get_feature_names_out()
    contribuciones = x_trans * clf.coef_[0]

    activos = [
        (formatear_factor(n), float(c))
        for n, c in zip(nombres, contribuciones)
        if abs(c) > 1e-6
    ]
    activos.sort(key=lambda item: abs(item[1]), reverse=True)

    return [
        {
            "factor": nombre,
            "efecto": "aumenta_riesgo" if valor > 0 else "reduce_riesgo",
            "impacto": round(abs(valor), 3),
        }
        for nombre, valor in activos[:top_n]
    ]


def clasificar_riesgo(prob: float) -> tuple[str, str]:
    if prob >= artefacto["umbral_alto"]:
        return (
            "Alto",
            "Priorizar monitoreo en ruta, validar estado con el transportista y alertar preventivamente.",
        )
    if prob >= artefacto["umbral_medio"]:
        return (
            "Medio",
            "Mantener seguimiento estándar y verificar cumplimiento al llegar a la mitad del plazo.",
        )
    return (
        "Bajo",
        "Despacho dentro de parámetros normales; no requiere intervención adicional.",
    )


@app.get("/health")
def health():
    return {"status": "ok", "modelo": artefacto["modelo_seleccionado"], "version": artefacto["version"]}


@app.get("/opciones")
def obtener_opciones():
    """Devuelve las listas válidas para llenar los <select> del frontend."""
    return artefacto["opciones"]


@app.get("/metricas")
def obtener_metricas():
    """Devuelve métricas reales de evaluación del modelo para mostrar en un panel técnico."""
    return {
        "modelo_activo": artefacto["modelo_seleccionado"],
        "tasa_base_retraso_pct": artefacto["tasa_base_retraso"],
        "registros_entrenamiento": artefacto["total_entrenamiento"],
        "umbrales": {
            "medio_desde_pct": round(artefacto["umbral_medio"] * 100, 1),
            "alto_desde_pct": round(artefacto["umbral_alto"] * 100, 1),
        },
        "comparativa_modelos": artefacto["metricas"],
    }


@app.get("/en-transito")
def obtener_en_transito():
    """Devuelve los pedidos actualmente en tránsito ordenados por mayor riesgo."""
    return {"total": len(artefacto["en_transito"]), "pedidos": artefacto["en_transito"]}


@app.post("/predecir")
def predecir(pedido: PedidoInput):
    mapa_plazo = artefacto["opciones"]["plazo_por_almacen"]
    plazo_estandar = pedido.plazo_estandar_dias or mapa_plazo.get(pedido.nombre_almacen)

    if plazo_estandar is None:
        raise HTTPException(
            status_code=422,
            detail=f"Almacén '{pedido.nombre_almacen}' no encontrado; envía 'plazo_estandar_dias' explícitamente.",
        )

    f_ped = pd.Timestamp(pedido.fecha_pedido)
    f_des = pd.Timestamp(pedido.fecha_despacho)
    f_com = pd.Timestamp(pedido.fecha_compromiso)

    plazo_comprometido = int((f_com - f_des).days)
    dias_espera = int((f_des - f_ped).days)

    fila = pd.DataFrame(
        [
            {
                "Destino": pedido.destino,
                "Nombre_Transportista": pedido.nombre_transportista,
                "Nombre_Almacen": pedido.nombre_almacen,
                "Plazo_Comprometido": plazo_comprometido,
                "Plazo_Estandar_Dias": int(plazo_estandar),
                "Dias_Espera": dias_espera,
                "Cantidad_Total": pedido.cantidad_total,
                "N_Productos": pedido.n_productos,
                "Mes": int(f_des.month),
                "Dia_Semana": int(f_des.dayofweek),
                "Semana": int(f_des.isocalendar().week),
            }
        ]
    )

    prob = float(modelo.predict_proba(fila)[0, 1])
    nivel, recomendacion = clasificar_riesgo(prob)
    factores = explicar_prediccion(fila, top_n=3)

    return {
        "probabilidad_retraso": round(prob * 100, 1),
        "nivel_riesgo": nivel,
        "recomendacion": recomendacion,
        "variables_calculadas": {
            "plazo_comprometido_dias": plazo_comprometido,
            "dias_espera": dias_espera,
            "plazo_estandar_usado": int(plazo_estandar),
        },
        "factores_principales": factores,
    }
