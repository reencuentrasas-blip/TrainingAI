
import json
import re
import unicodedata
from datetime import date, datetime
from pathlib import Path

import joblib
import pandas as pd

from django.conf import settings
from django.contrib.auth.decorators import login_required
from django.shortcuts import render

from services.mongodb.database import obtener_base_datos

from .cnn import cargar_analisis_cnn
from .logica_proposicional import evaluar_logica_proposicional


# =====================================================
# RUTAS DEL PROYECTO
# =====================================================

BASE_DIR = Path(settings.BASE_DIR)
RUTA_ENTRENADOS = BASE_DIR / "modelos_ia" / "entrenados"
RUTA_DATASET = BASE_DIR / "datos_sinteticos" / "dataset_capacitacion.csv"

RUTA_MODELO = RUTA_ENTRENADOS / "random_forest_capacitacion.joblib"
RUTA_METRICAS = RUTA_ENTRENADOS / "metricas_random_forest.json"

RUTA_MODELO_KMEANS = RUTA_ENTRENADOS / "kmeans_capacitacion.joblib"
RUTA_METRICAS_KMEANS = RUTA_ENTRENADOS / "metricas_kmeans.json"

RUTA_MODELO_PCA = RUTA_ENTRENADOS / "pca_capacitacion.joblib"
RUTA_METRICAS_PCA = RUTA_ENTRENADOS / "metricas_pca.json"
RUTA_RESULTADOS_PCA = RUTA_ENTRENADOS / "resultados_pca.csv"

RUTA_MODELO_DEEP_LEARNING = RUTA_ENTRENADOS / "deep_learning_capacitacion.keras"
RUTA_ESCALADOR_DEEP_LEARNING = RUTA_ENTRENADOS / "escalador_deep_learning.joblib"
RUTA_METRICAS_DEEP_LEARNING = RUTA_ENTRENADOS / "metricas_deep_learning.json"
RUTA_CONFIGURACION_DEEP_LEARNING = RUTA_ENTRENADOS / "configuracion_deep_learning.json"

ORIGEN_CAPACITACIONES = "asignacion_por_departamento"

VARIABLES_ENTRADA = [
    "antiguedad_dias",
    "cursos_asignados",
    "cursos_completados",
    "cursos_pendientes",
    "porcentaje_cumplimiento",
    "dias_para_vencimiento",
    "reprogramaciones",
    "horas_capacitacion",
    "asistencia_porcentaje",
    "promedio_evaluaciones",
]


# =====================================================
# FUNCIONES AUXILIARES
# =====================================================

def obtener_entero(valor, predeterminado=0):
    try:
        return int(valor or 0)
    except (ValueError, TypeError):
        return predeterminado


def porcentaje(parte, total):
    if not total:
        return 0
    return round(parte / total * 100, 2)


def normalizar_texto(texto):
    texto = str(texto or "").strip().lower()
    return "".join(
        caracter
        for caracter in unicodedata.normalize("NFD", texto)
        if unicodedata.category(caracter) != "Mn"
    )


def cargar_json(ruta):
    if not ruta.exists():
        raise FileNotFoundError(
            f"No se encontró el archivo requerido: {ruta}"
        )

    with open(ruta, "r", encoding="utf-8") as archivo:
        return json.load(archivo)


def convertir_fecha(valor):
    """Convierte fechas de MongoDB o cadenas ISO a date."""
    if isinstance(valor, datetime):
        return valor.date()

    if isinstance(valor, date):
        return valor

    if isinstance(valor, str) and valor.strip():
        texto = valor.strip()

        try:
            return datetime.fromisoformat(
                texto.replace("Z", "+00:00")
            ).date()
        except ValueError:
            formatos = (
                "%Y-%m-%d",
                "%d/%m/%Y",
                "%Y/%m/%d",
            )

            for formato in formatos:
                try:
                    return datetime.strptime(texto, formato).date()
                except ValueError:
                    continue

    return None


def es_riesgo_alto(valor):
    if valor is True:
        return True

    if valor is False or valor is None:
        return False

    if isinstance(valor, (int, float)):
        return valor == 1

    return normalizar_texto(valor) in {
        "1", "true", "alto", "riesgo alto", "high"
    }


def crear_filtro_busqueda_empleado(busqueda):
    """
    Busca coincidencias por número, nombre, apellidos,
    nombre completo o puesto.
    """
    expresion = re.escape(busqueda.strip())

    return {
        "$or": [
            {
                "numero_empleado": {
                    "$regex": expresion,
                    "$options": "i",
                }
            },
            {
                "nombre": {
                    "$regex": expresion,
                    "$options": "i",
                }
            },
            {
                "apellido": {
                    "$regex": expresion,
                    "$options": "i",
                }
            },
            {
                "apellidos": {
                    "$regex": expresion,
                    "$options": "i",
                }
            },
            {
                "nombre_completo": {
                    "$regex": expresion,
                    "$options": "i",
                }
            },
            {
                "puesto": {
                    "$regex": expresion,
                    "$options": "i",
                }
            },
        ]
    }


# =====================================================
# RANDOM FOREST
# =====================================================

def cargar_analisis_random_forest():
    for archivo in [RUTA_DATASET, RUTA_MODELO, RUTA_METRICAS]:
        if not archivo.exists():
            raise FileNotFoundError(
                f"No se encontró el archivo requerido: {archivo}"
            )

    metricas = cargar_json(RUTA_METRICAS)
    dataset = pd.read_csv(RUTA_DATASET)

    columnas_requeridas = VARIABLES_ENTRADA + [
        "empleado_id",
        "riesgo_incumplimiento",
    ]

    faltantes = [
        columna for columna in columnas_requeridas
        if columna not in dataset.columns
    ]

    if faltantes:
        raise ValueError(
            "Faltan columnas en el dataset: " + ", ".join(faltantes)
        )

    if dataset.empty:
        raise ValueError("El dataset sintético está vacío.")

    datos_modelo = joblib.load(RUTA_MODELO)

    if not isinstance(datos_modelo, dict):
        raise ValueError(
            "El archivo del modelo no tiene el formato esperado."
        )

    modelo = datos_modelo.get("modelo")
    variables = datos_modelo.get("variables", VARIABLES_ENTRADA)

    if modelo is None:
        raise ValueError("No se encontró el clasificador entrenado.")

    if variables != VARIABLES_ENTRADA:
        raise ValueError(
            "Las variables del modelo no coinciden con las esperadas."
        )

    ejemplos = dataset.head(10).copy()
    predicciones = modelo.predict(ejemplos[variables])
    probabilidades = modelo.predict_proba(ejemplos[variables])

    clases = list(modelo.classes_)

    if 0 not in clases or 1 not in clases:
        raise ValueError("El modelo no contiene las clases esperadas.")

    posicion_bajo = clases.index(0)
    posicion_alto = clases.index(1)

    resultados = []

    for indice, (_, registro) in enumerate(ejemplos.iterrows()):
        riesgo = int(predicciones[indice])

        resultados.append({
            "empleado_id": str(registro["empleado_id"]),
            "cursos_asignados": obtener_entero(
                registro["cursos_asignados"]
            ),
            "cursos_pendientes": obtener_entero(
                registro["cursos_pendientes"]
            ),
            "cumplimiento": round(
                float(registro["porcentaje_cumplimiento"]), 2
            ),
            "riesgo_real": obtener_entero(
                registro["riesgo_incumplimiento"]
            ),
            "riesgo_predicho": riesgo,
            "probabilidad_bajo": round(
                float(probabilidades[indice][posicion_bajo]) * 100, 2
            ),
            "probabilidad_alto": round(
                float(probabilidades[indice][posicion_alto]) * 100, 2
            ),
            "estado": "Riesgo alto" if riesgo == 1 else "Riesgo bajo",
        })

    riesgos = dataset["riesgo_incumplimiento"].value_counts()
    total = len(dataset)

    return {
        "metricas": metricas,
        "total_registros": total,
        "riesgo_bajo": int(riesgos.get(0, 0)),
        "riesgo_alto": int(riesgos.get(1, 0)),
        "porcentaje_bajo": porcentaje(
            int(riesgos.get(0, 0)), total
        ),
        "porcentaje_alto": porcentaje(
            int(riesgos.get(1, 0)), total
        ),
        "resultados": resultados,
        "total_entrenamiento": metricas.get(
            "registros_entrenamiento", 0
        ),
        "total_prueba": metricas.get("registros_prueba", 0),
    }


# =====================================================
# DEEP LEARNING
# =====================================================

def cargar_analisis_deep_learning():
    archivos = [
        RUTA_DATASET,
        RUTA_MODELO_DEEP_LEARNING,
        RUTA_ESCALADOR_DEEP_LEARNING,
        RUTA_METRICAS_DEEP_LEARNING,
        RUTA_CONFIGURACION_DEEP_LEARNING,
    ]

    for archivo in archivos:
        if not archivo.exists():
            raise FileNotFoundError(
                f"No se encontró el archivo requerido: {archivo}"
            )

    try:
        import tensorflow as tf
    except ImportError as error:
        raise ImportError(
            "No se pudo importar TensorFlow. "
            "Verifique que esté instalado en el entorno virtual."
        ) from error

    metricas = cargar_json(RUTA_METRICAS_DEEP_LEARNING)
    configuracion = cargar_json(RUTA_CONFIGURACION_DEEP_LEARNING)
    dataset = pd.read_csv(RUTA_DATASET)

    if dataset.empty:
        raise ValueError(
            "El dataset utilizado por Deep Learning está vacío."
        )

    if configuracion.get("columnas_caracteristicas", []) != VARIABLES_ENTRADA:
        raise ValueError(
            "Las variables configuradas para Deep Learning "
            "no coinciden con las utilizadas por el sistema."
        )

    columnas_requeridas = VARIABLES_ENTRADA + [
        "empleado_id",
        "riesgo_incumplimiento",
    ]

    faltantes = [
        columna for columna in columnas_requeridas
        if columna not in dataset.columns
    ]

    if faltantes:
        raise ValueError(
            "Faltan columnas en el dataset de Deep Learning: "
            + ", ".join(faltantes)
        )

    ejemplos = dataset.head(10).copy()
    datos_entrada = ejemplos[VARIABLES_ENTRADA].copy()

    for columna in VARIABLES_ENTRADA:
        datos_entrada[columna] = pd.to_numeric(
            datos_entrada[columna], errors="raise"
        )

    if datos_entrada.isnull().any().any():
        raise ValueError(
            "Los datos de entrada contienen valores vacíos."
        )

    modelo = tf.keras.models.load_model(
        RUTA_MODELO_DEEP_LEARNING,
        compile=False
    )

    escalador = joblib.load(RUTA_ESCALADOR_DEEP_LEARNING)

    if not hasattr(escalador, "transform"):
        raise ValueError(
            "El archivo del escalador no contiene un transformador válido."
        )

    datos_escalados = escalador.transform(datos_entrada)

    predicciones_probabilidad = modelo.predict(
        datos_escalados, verbose=0
    ).reshape(-1)

    umbral = float(
        configuracion.get("umbral_clasificacion", 0.5)
    )

    resultados = []

    for indice, (_, registro) in enumerate(ejemplos.iterrows()):
        probabilidad_alto = max(
            0.0,
            min(1.0, float(predicciones_probabilidad[indice]))
        )

        probabilidad_bajo = 1.0 - probabilidad_alto
        riesgo = 1 if probabilidad_alto >= umbral else 0

        resultados.append({
            "empleado_id": str(registro["empleado_id"]),
            "cursos_asignados": obtener_entero(
                registro["cursos_asignados"]
            ),
            "cursos_pendientes": obtener_entero(
                registro["cursos_pendientes"]
            ),
            "cumplimiento": round(
                float(registro["porcentaje_cumplimiento"]), 2
            ),
            "riesgo_real": obtener_entero(
                registro["riesgo_incumplimiento"]
            ),
            "riesgo_predicho": riesgo,
            "probabilidad_bajo": round(probabilidad_bajo * 100, 2),
            "probabilidad_alto": round(probabilidad_alto * 100, 2),
            "estado": "Riesgo alto" if riesgo == 1 else "Riesgo bajo",
        })

    metricas["accuracy_porcentaje"] = round(
        float(metricas.get("accuracy", 0)) * 100, 2
    )
    metricas["precision_porcentaje"] = round(
        float(metricas.get("precision", 0)) * 100, 2
    )
    metricas["recall_porcentaje"] = round(
        float(metricas.get("recall", 0)) * 100, 2
    )
    metricas["f1_score_porcentaje"] = round(
        float(metricas.get("f1_score", 0)) * 100, 2
    )
    metricas["auc_roc_porcentaje"] = round(
        float(metricas.get("auc_roc", 0)) * 100, 2
    )
    metricas["auc_precision_recall_porcentaje"] = round(
        float(metricas.get("auc_precision_recall", 0)) * 100, 2
    )

    return {
        "metricas_deep_learning": metricas,
        "resultados_deep_learning": resultados,
        "total_registros_deep_learning": metricas.get(
            "registros_totales", len(dataset)
        ),
        "total_entrenamiento_deep_learning": metricas.get(
            "registros_entrenamiento", 0
        ),
        "total_prueba_deep_learning": metricas.get(
            "registros_prueba", 0
        ),
        "epocas_deep_learning": metricas.get(
            "epocas_ejecutadas", 0
        ),
        "umbral_deep_learning": umbral,
    }


# =====================================================
# K-MEANS
# =====================================================

def cargar_analisis_kmeans():
    for archivo in [RUTA_MODELO_KMEANS, RUTA_METRICAS_KMEANS]:
        if not archivo.exists():
            raise FileNotFoundError(
                f"No se encontró el archivo requerido: {archivo}"
            )

    metricas = cargar_json(RUTA_METRICAS_KMEANS)
    datos_modelo = joblib.load(RUTA_MODELO_KMEANS)

    if not isinstance(datos_modelo, dict):
        raise ValueError(
            "El archivo de K-Means no tiene el formato esperado."
        )

    pipeline = datos_modelo.get("pipeline")
    variables = datos_modelo.get("variables", [])

    if pipeline is None:
        raise ValueError(
            "No se encontró el pipeline entrenado de K-Means."
        )

    if not variables:
        raise ValueError("No se encontraron las variables de K-Means.")

    perfiles = metricas.get("grupos", [])

    if not perfiles:
        raise ValueError(
            "No se encontraron los perfiles de agrupación."
        )

    perfiles = sorted(
        perfiles,
        key=lambda perfil: perfil.get("grupo", 0)
    )

    datos_perfiles = {
        "labels": [
            perfil.get("perfil", "Sin nombre")
            for perfil in perfiles
        ],
        "valores": [
            perfil.get("cantidad", 0)
            for perfil in perfiles
        ],
        "porcentajes": [
            perfil.get("porcentaje", 0)
            for perfil in perfiles
        ],
    }

    return {
        "metricas_kmeans": metricas,
        "perfiles_kmeans": perfiles,
        "total_registros_kmeans": metricas.get("total_registros", 0),
        "numero_grupos_kmeans": metricas.get(
            "numero_grupos", len(perfiles)
        ),
        "silhouette_score": metricas.get("silhouette_score", 0),
        "datos_perfiles_kmeans": datos_perfiles,
    }


# =====================================================
# PCA
# =====================================================

def cargar_analisis_pca():
    archivos = [
        RUTA_MODELO_PCA,
        RUTA_METRICAS_PCA,
        RUTA_RESULTADOS_PCA,
    ]

    for archivo in archivos:
        if not archivo.exists():
            raise FileNotFoundError(
                f"No se encontró el archivo requerido: {archivo}"
            )

    metricas = cargar_json(RUTA_METRICAS_PCA)
    datos = pd.read_csv(RUTA_RESULTADOS_PCA)

    columnas_requeridas = [
        "empleado_id",
        "componente_1",
        "componente_2",
        "grupo_kmeans",
    ]

    faltantes = [
        columna for columna in columnas_requeridas
        if columna not in datos.columns
    ]

    if faltantes:
        raise ValueError(
            "Faltan columnas en los resultados PCA: "
            + ", ".join(faltantes)
        )

    if datos.empty:
        raise ValueError("El archivo de resultados PCA está vacío.")

    if datos[columnas_requeridas].isnull().any().any():
        raise ValueError(
            "Los resultados PCA contienen valores nulos."
        )

    datos["componente_1"] = pd.to_numeric(
        datos["componente_1"], errors="raise"
    )
    datos["componente_2"] = pd.to_numeric(
        datos["componente_2"], errors="raise"
    )
    datos["grupo_kmeans"] = pd.to_numeric(
        datos["grupo_kmeans"], errors="raise"
    ).astype(int)

    if not datos[
        ["componente_1", "componente_2"]
    ].notna().all().all():
        raise ValueError(
            "Se encontraron coordenadas PCA no válidas."
        )

    cantidades_grupos = datos.groupby("grupo_kmeans").size()

    muestra = (
        datos.groupby("grupo_kmeans", group_keys=False)
        .sample(
            n=min(1500, int(cantidades_grupos.min())),
            random_state=42
        )
        .sort_values("grupo_kmeans")
    )

    puntos = []

    for _, registro in muestra.iterrows():
        puntos.append({
            "x": round(float(registro["componente_1"]), 4),
            "y": round(float(registro["componente_2"]), 4),
            "grupo": int(registro["grupo_kmeans"]),
        })

    distribucion = datos["grupo_kmeans"].value_counts().sort_index()
    grupos = []

    for grupo, cantidad in distribucion.items():
        grupos.append({
            "grupo": int(grupo),
            "cantidad": int(cantidad),
            "porcentaje": porcentaje(int(cantidad), len(datos)),
        })

    return {
        "metricas_pca": metricas,
        "total_registros_pca": len(datos),
        "puntos_pca": puntos,
        "grupos_pca": grupos,
        "total_puntos_grafica_pca": len(puntos),
    }


# =====================================================
# SEGUIMIENTO INDIVIDUAL DEL EMPLEADO
# =====================================================

def cargar_seguimiento_individual(db, request, contexto):
    """
    La búsqueda individual utiliza sus propios parámetros:
    buscar_empleado y empleado.
    No modifica los filtros generales del listado.
    """

    busqueda_individual = request.GET.get(
        "buscar_empleado", ""
    ).strip()

    numero_empleado = request.GET.get(
        "empleado", ""
    ).strip()

    contexto["buscar_empleado"] = busqueda_individual
    contexto["empleados_encontrados"] = []
    contexto["empleado_seleccionado"] = None
    contexto["capacitaciones_empleado"] = []
    contexto["resumen_empleado"] = {}

    if busqueda_individual:
        filtro = crear_filtro_busqueda_empleado(
            busqueda_individual
        )

        contexto["empleados_encontrados"] = list(
            db.empleados.find(
                filtro,
                {"_id": 0}
            )
            .sort("numero_empleado", 1)
            .limit(20)
        )

    if not numero_empleado:
        return

    empleado = db.empleados.find_one(
        {"numero_empleado": numero_empleado},
        {"_id": 0}
    )

    if not empleado:
        contexto["error_logica"] = (
            "No se encontró el empleado seleccionado."
        )
        return

    filtro_individual = {
        "empleado_id": numero_empleado,
        "origen": ORIGEN_CAPACITACIONES,
    }

    capacitaciones = list(
        db.capacitaciones.find(
            filtro_individual,
            {"_id": 0}
        ).sort("fecha_limite", 1)
    )

    cursos_ids = list({
        capacitacion.get("curso_id")
        for capacitacion in capacitaciones
        if capacitacion.get("curso_id")
    })

    cursos = {}

    if cursos_ids:
        cursos = {
            curso["curso_id"]: curso
            for curso in db.cursos.find(
                {"curso_id": {"$in": cursos_ids}},
                {"_id": 0}
            )
        }

    hoy = date.today()

    for capacitacion in capacitaciones:
        curso = cursos.get(
            capacitacion.get("curso_id"),
            {}
        )

        capacitacion["nombre_curso"] = curso.get(
            "nombre",
            "Curso no encontrado"
        )

        fecha_limite = convertir_fecha(
            capacitacion.get("fecha_limite")
        )

        if fecha_limite:
            capacitacion["dias_restantes"] = (
                fecha_limite - hoy
            ).days
        else:
            capacitacion["dias_restantes"] = None

        capacitacion["riesgo_alto_individual"] = es_riesgo_alto(
            capacitacion.get("riesgo_incumplimiento")
        )

    contexto["empleado_seleccionado"] = empleado
    contexto["capacitaciones_empleado"] = capacitaciones

    estados = [
        normalizar_texto(c.get("estado"))
        for c in capacitaciones
    ]

    resumen = {
        "total": len(capacitaciones),
        "completadas": estados.count("completada"),
        "pendientes": estados.count("pendiente"),
        "vencidas": estados.count("vencida"),
        "en_progreso": estados.count("en_progreso")
        + estados.count("en progreso"),
        "riesgo_alto": sum(
            c["riesgo_alto_individual"]
            for c in capacitaciones
        ),
    }

    contexto["resumen_empleado"] = resumen

    try:
        resultado_logico = evaluar_logica_proposicional(
            capacitaciones
        )
        contexto.update(resultado_logico)

    except Exception as error:
        contexto["error_logica"] = str(error)


# =====================================================
# VISTA PRINCIPAL DE ANÁLISIS
# =====================================================

@login_required
def analisis_ia(request):

    contexto = {
        "error_mongo": "",
        "error_modelo": "",
        "error_deep_learning": "",
        "error_cnn": "",
        "error_kmeans": "",
        "error_pca": "",
        "error_logica": "",

        # Búsqueda y selección individual
        "buscar_empleado": request.GET.get(
            "buscar_empleado", ""
        ).strip(),
        "empleados_encontrados": [],
        "empleado_seleccionado": None,
        "capacitaciones_empleado": [],
        "resumen_empleado": {},

        # Filtros generales
        "empleados": [],
        "busqueda": request.GET.get("q", "").strip(),
        "departamento_filtro": request.GET.get(
            "departamento", ""
        ).strip(),

        # Estadísticas generales
        "total_empleados": 0,
        "total_capacitaciones": 0,
        "total_completadas": 0,
        "total_pendientes": 0,
        "total_vencidas": 0,
        "total_en_progreso": 0,
        "total_riesgo_alto": 0,

        "porcentaje_completadas": 0,
        "porcentaje_vencidas": 0,
        "porcentaje_riesgo": 0,

        "datos_estados": {"labels": [], "valores": []},
        "datos_departamentos": {"labels": [], "valores": []},

        # Random Forest
        "metricas": {},
        "resultados": [],
        "total_registros": 0,
        "riesgo_bajo": 0,
        "riesgo_alto": 0,
        "porcentaje_bajo": 0,
        "porcentaje_alto": 0,
        "total_entrenamiento": 0,
        "total_prueba": 0,

        # Deep Learning
        "metricas_deep_learning": {},
        "resultados_deep_learning": [],
        "total_registros_deep_learning": 0,
        "total_entrenamiento_deep_learning": 0,
        "total_prueba_deep_learning": 0,
        "epocas_deep_learning": 0,
        "umbral_deep_learning": 0.5,

        # CNN
        "cnn_exactitud": 0,
        "cnn_precision": 0,
        "cnn_sensibilidad": 0,
        "cnn_f1": 0,
        "cnn_auc_roc": 0,
        "cnn_auc_pr": 0,
        "cnn_entrenamiento": 0,
        "cnn_validacion": 0,
        "cnn_prueba": 0,
        "cnn_epocas": 0,
        "cnn_registros_totales": 0,
        "cnn_matriz_00": 0,
        "cnn_matriz_01": 0,
        "cnn_matriz_10": 0,
        "cnn_matriz_11": 0,
        "cnn_umbral": 50,
        "cnn_predicciones": [],
        "cnn_variables": [],

        # K-Means
        "datos_perfiles_kmeans": {
            "labels": [],
            "valores": [],
            "porcentajes": [],
        },
        "perfiles_kmeans": [],

        # PCA
        "metricas_pca": {},
        "total_registros_pca": 0,
        "puntos_pca": [],
        "grupos_pca": [],
        "total_puntos_grafica_pca": 0,

        # Lógica proposicional
        "proposiciones_logicas": {
            "p": False,
            "q": False,
            "r": False,
        },
        "resultado_logico": "",
        "nivel_logico": "",
        "expresion_logica": "",
        "recomendacion_logica": "",
        "total_capacitaciones_logica": 0,
        "dias_limite_logica": 30,
        "total_vencidas_logica": 0,
        "total_proximas_vencer_logica": 0,
        "total_riesgo_alto_logica": 0,

        # Paginación y departamentos
        "departamentos": [],
        "total_resultados": 0,
        "pagina_actual": 1,
        "total_paginas": 1,
        "tiene_anterior": False,
        "tiene_siguiente": False,
        "pagina_anterior": 1,
        "pagina_siguiente": 1,
    }

    # =================================================
    # 1. CONSULTA A MONGODB
    # =================================================

    try:
        db = obtener_base_datos()
        db.client.admin.command("ping")

        filtro_capacitaciones = {}

        total_empleados = db.empleados.count_documents({})
        total_capacitaciones = db.capacitaciones.count_documents(
            filtro_capacitaciones
        )

        # Estadísticas por estado
        estados = list(db.capacitaciones.aggregate([
            {"$match": filtro_capacitaciones},
            {
                "$group": {
                    "_id": "$estado",
                    "total": {"$sum": 1},
                }
            },
        ]))

        conteo_estados = {
            item["_id"]: item["total"]
            for item in estados
        }

        completadas = conteo_estados.get("completada", 0)
        pendientes = conteo_estados.get("pendiente", 0)
        vencidas = conteo_estados.get("vencida", 0)
        en_progreso = conteo_estados.get("en_progreso", 0)

        # Estadísticas por riesgo
        riesgos = list(db.capacitaciones.aggregate([
            {"$match": filtro_capacitaciones},
            {
                "$group": {
                    "_id": "$riesgo_incumplimiento",
                    "total": {"$sum": 1},
                }
            },
        ]))

        conteo_riesgos = {
            item["_id"]: item["total"]
            for item in riesgos
        }

        riesgo_alto = conteo_riesgos.get(1, 0)

        contexto.update({
            "total_empleados": total_empleados,
            "total_capacitaciones": total_capacitaciones,
            "total_completadas": completadas,
            "total_pendientes": pendientes,
            "total_vencidas": vencidas,
            "total_en_progreso": en_progreso,
            "total_riesgo_alto": riesgo_alto,
            "porcentaje_completadas": porcentaje(
                completadas, total_capacitaciones
            ),
            "porcentaje_vencidas": porcentaje(
                vencidas, total_capacitaciones
            ),
            "porcentaje_riesgo": porcentaje(
                riesgo_alto, total_capacitaciones
            ),
            "datos_estados": {
                "labels": [
                    "Completadas",
                    "Pendientes",
                    "Vencidas",
                    "En progreso",
                ],
                "valores": [
                    completadas,
                    pendientes,
                    vencidas,
                    en_progreso,
                ],
            },
        })

        # Departamentos
        departamentos = db.empleados.distinct("departamento")
        departamentos = sorted([
            departamento
            for departamento in departamentos
            if departamento
        ])

        contexto["departamentos"] = departamentos

        resumen_departamentos = list(db.empleados.aggregate([
            {
                "$group": {
                    "_id": {
                        "$ifNull": [
                            "$departamento",
                            "Sin departamento",
                        ]
                    },
                    "total": {"$sum": 1},
                }
            },
            {"$sort": {"total": -1}},
            {"$limit": 10},
        ]))

        contexto["datos_departamentos"] = {
            "labels": [
                str(item["_id"])
                for item in resumen_departamentos
            ],
            "valores": [
                item["total"]
                for item in resumen_departamentos
            ],
        }

        # =================================================
        # 2. FILTRO GENERAL DE EMPLEADOS
        # =================================================

        filtro_empleados = {}
        busqueda = contexto["busqueda"]
        departamento_filtro = contexto["departamento_filtro"]

        if busqueda:
            filtro_empleados["$or"] = [
                {
                    "numero_empleado": {
                        "$regex": re.escape(busqueda),
                        "$options": "i",
                    }
                },
                {
                    "nombre": {
                        "$regex": re.escape(busqueda),
                        "$options": "i",
                    }
                },
                {
                    "apellido": {
                        "$regex": re.escape(busqueda),
                        "$options": "i",
                    }
                },
                {
                    "puesto": {
                        "$regex": re.escape(busqueda),
                        "$options": "i",
                    }
                },
            ]

        if departamento_filtro:
            filtro_empleados["departamento"] = departamento_filtro

        total_resultados = db.empleados.count_documents(
            filtro_empleados
        )

        por_pagina = 10

        try:
            pagina = int(request.GET.get("page", 1))
        except (ValueError, TypeError):
            pagina = 1

        total_paginas = max(
            1,
            (total_resultados + por_pagina - 1) // por_pagina
        )

        pagina = max(1, min(pagina, total_paginas))

        empleados = list(
            db.empleados.find(
                filtro_empleados,
                {"_id": 0},
            )
            .sort("numero_empleado", 1)
            .skip((pagina - 1) * por_pagina)
            .limit(por_pagina)
        )

        contexto.update({
            "empleados": empleados,
            "total_resultados": total_resultados,
            "pagina_actual": pagina,
            "total_paginas": total_paginas,
            "tiene_anterior": pagina > 1,
            "tiene_siguiente": pagina < total_paginas,
            "pagina_anterior": pagina - 1,
            "pagina_siguiente": pagina + 1,
        })

        # =================================================
        # 3. BÚSQUEDA Y EVALUACIÓN INDIVIDUAL
        # =================================================

        cargar_seguimiento_individual(
            db,
            request,
            contexto
        )

    except Exception as error:
        contexto["error_mongo"] = str(error)

    # =================================================
    # 4. RANDOM FOREST
    # =================================================

    try:
        contexto.update(cargar_analisis_random_forest())
    except Exception as error:
        contexto["error_modelo"] = str(error)

    # =================================================
    # 5. DEEP LEARNING
    # =================================================

    try:
        contexto.update(cargar_analisis_deep_learning())
    except Exception as error:
        contexto["error_deep_learning"] = str(error)

    # =================================================
    # 6. CNN
    # =================================================

    try:
        contexto.update(cargar_analisis_cnn())
    except Exception as error:
        contexto["error_cnn"] = str(error)

    # =================================================
    # 7. K-MEANS
    # =================================================

    try:
        contexto.update(cargar_analisis_kmeans())
    except Exception as error:
        contexto["error_kmeans"] = str(error)

    # =================================================
    # 8. PCA
    # =================================================

    try:
        contexto.update(cargar_analisis_pca())
    except Exception as error:
        contexto["error_pca"] = str(error)

    # =================================================
    # 9. RECOMENDACIONES GENERALES
    # =================================================

    contexto["recomendaciones"] = [
        {
            "titulo": "Atender capacitaciones vencidas",
            "descripcion": (
                "Revisar las asignaciones vencidas y establecer "
                "un seguimiento para regularizar su cumplimiento."
            ),
        },
        {
            "titulo": "Dar seguimiento a cursos pendientes",
            "descripcion": (
                "Identificar las capacitaciones pendientes y "
                "priorizarlas de acuerdo con su fecha límite."
            ),
        },
        {
            "titulo": "Revisar asignaciones de alto riesgo",
            "descripcion": (
                "Analizar las asignaciones marcadas con riesgo "
                "alto para determinar qué acciones de seguimiento "
                "son necesarias."
            ),
        },
        {
            "titulo": "Evaluar el cumplimiento por departamento",
            "descripcion": (
                "Comparar la distribución de capacitaciones entre "
                "departamentos para identificar áreas que requieren "
                "mayor seguimiento."
            ),
        },
    ]

    return render(
        request,
        "dashboard/analisis_ia.html",
        contexto,
    )
