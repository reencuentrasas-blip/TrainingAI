
from pathlib import Path
import sys
import random
from datetime import datetime, timedelta
from pymongo import UpdateOne

BASE_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(BASE_DIR))

from services.mongodb.database import obtener_base_datos


# CONFIGURACION


OBJETIVO_EMPLEADOS = 2000
OBJETIVO_CURSOS = 1000
OBJETIVO_CAPACITACIONES = 5000
OBJETIVO_EVALUACIONES = 2000

random.seed(42)

db = obtener_base_datos()

NOMBRES = [
    "Ana", "Carlos", "Maria", "Jose", "Fernanda",
    "Luis", "Camila", "Daniel", "Valeria", "Miguel",
    "Sofia", "Diego", "Andrea", "Alejandro", "Gabriela",
    "Fernando", "Daniela", "Ricardo", "Ximena", "Jorge",
    "Paola", "Eduardo", "Mariana", "Roberto", "Natalia",
    "Emilio", "Isabella", "Adrian", "Regina", "Santiago"
]

APELLIDOS = [
    "Hernandez", "Garcia", "Martinez", "Lopez", "Gonzalez",
    "Perez", "Rodriguez", "Sanchez", "Ramirez", "Torres",
    "Flores", "Rivera", "Gomez", "Diaz", "Cruz",
    "Morales", "Ortiz", "Reyes", "Castillo", "Jimenez"
]

DEPARTAMENTOS = [
    "Sistemas", "Recursos Humanos", "Finanzas",
    "Produccion", "Logistica", "Administracion",
    "Ventas", "Marketing", "Calidad", "Operaciones"
]

PUESTOS = [
    "Analista", "Auxiliar", "Coordinador", "Supervisor",
    "Gerente", "Especialista", "Tecnico", "Desarrollador",
    "Administrador", "Ingeniero"
]

CATEGORIAS = [
    "Normatividad", "Seguridad", "Tecnologia",
    "Administracion", "Liderazgo", "Calidad",
    "Desarrollo profesional", "Productividad",
    "Comunicacion", "Procesos"
]

TEMAS = [
    "Induccion empresarial", "Seguridad industrial",
    "Uso de equipo de proteccion", "Proteccion de datos",
    "Ciberseguridad", "Trabajo en equipo",
    "Liderazgo organizacional", "Gestion de proyectos",
    "Excel empresarial", "Atencion al cliente",
    "Comunicacion efectiva", "Prevencion de riesgos",
    "Calidad en procesos", "Administracion del tiempo",
    "Manejo de conflictos", "Etica profesional",
    "Transformacion digital", "Analisis de datos",
    "Innovacion empresarial", "Gestion documental"
]

FECHA_BASE = datetime(2026, 1, 1)


# FUNCIONES AUXILIARES


def insertar_en_lotes(coleccion, documentos, tamano=1000):
    for inicio in range(0, len(documentos), tamano):
        lote = documentos[inicio:inicio + tamano]
        if lote:
            coleccion.insert_many(lote, ordered=False)


def obtener_ids(coleccion, campo):
    return set(coleccion.distinct(campo))


def mostrar_conteos():
    print("\n========== CONTEO ACTUAL ==========")
    for nombre in [
        "empleados", "cursos",
        "capacitaciones", "evaluaciones"
    ]:
        print(f"{nombre}: {db[nombre].count_documents({}):,}")



# 1. GENERAR EMPLEADOS


def generar_empleados():
    coleccion = db.empleados
    actuales = coleccion.count_documents({})
    faltantes = max(0, OBJETIVO_EMPLEADOS - actuales)

    print(f"\n[EMPLEADOS] Actual: {actuales:,} | Faltan: {faltantes:,}")

    existentes = obtener_ids(coleccion, "numero_empleado")
    documentos = []

    siguiente = 1
    while len(documentos) < faltantes:
        numero = f"EMP-{siguiente:05d}"
        siguiente += 1

        if numero in existentes:
            continue

        nombre = random.choice(NOMBRES)
        apellido = random.choice(APELLIDOS)

        documentos.append({
            "numero_empleado": numero,
            "nombre": f"{nombre} {apellido} {random.choice(APELLIDOS)}",
            "departamento": random.choice(DEPARTAMENTOS),
            "puesto": random.choice(PUESTOS),
            "antiguedad": random.randint(0, 25)
        })

        existentes.add(numero)

    insertar_en_lotes(coleccion, documentos)
    print(f"[OK] Empleados agregados: {len(documentos):,}")



# 2. GENERAR CURSOS


def generar_cursos():
    coleccion = db.cursos
    actuales = coleccion.count_documents({})
    faltantes = max(0, OBJETIVO_CURSOS - actuales)

    print(f"\n[CURSOS] Actual: {actuales:,} | Faltan: {faltantes:,}")

    existentes = obtener_ids(coleccion, "curso_id")
    documentos = []

    siguiente = 1
    while len(documentos) < faltantes:
        curso_id = f"CUR-{siguiente:05d}"
        siguiente += 1

        if curso_id in existentes:
            continue

        tema = random.choice(TEMAS)
        nivel = random.choice(["Basico", "Intermedio", "Avanzado"])

        documentos.append({
            "curso_id": curso_id,
            "nombre": f"{tema} - Nivel {nivel} {siguiente}",
            "categoria": random.choice(CATEGORIAS),
            "descripcion": (
                f"Capacitacion de nivel {nivel.lower()} "
                f"sobre {tema.lower()}, orientada al desarrollo "
                "de competencias laborales."
            ),
            "duracion_horas": random.choice([2, 4, 6, 8, 10, 12, 16, 20]),
            "prioridad": random.choice(["alta", "media", "baja"]),
            "prerequisitos": [],
            "estado": "activo",
            "origen": "dataset_sintetico"
        })

        existentes.add(curso_id)

    insertar_en_lotes(coleccion, documentos)
    print(f"[OK] Cursos agregados: {len(documentos):,}")



# 3. GENERAR CAPACITACIONES


def generar_capacitaciones():
    coleccion = db.capacitaciones
    actuales = coleccion.count_documents({})
    faltantes = max(0, OBJETIVO_CAPACITACIONES - actuales)

    print(
        f"\n[CAPACITACIONES] Actual: {actuales:,} "
        f"| Faltan: {faltantes:,}"
    )

    empleados = list(db.empleados.find(
        {}, {"_id": 0, "numero_empleado": 1}
    ))
    cursos = list(db.cursos.find(
        {}, {"_id": 0, "curso_id": 1}
    ))

    empleado_ids = [e["numero_empleado"] for e in empleados]
    curso_ids = [c["curso_id"] for c in cursos]

    if not empleado_ids or not curso_ids:
        raise ValueError("No hay empleados o cursos disponibles.")

    existentes = obtener_ids(coleccion, "asignacion_id")
    documentos = []

    siguiente = 1

    while len(documentos) < faltantes:
        empleado_id = random.choice(empleado_ids)
        curso_id = random.choice(curso_ids)

        asignacion_id = f"ASG-{empleado_id}-{curso_id}-{siguiente:06d}"
        siguiente += 1

        if asignacion_id in existentes:
            continue

        fecha_asignacion = FECHA_BASE + timedelta(
            days=random.randint(0, 330)
        )
        fecha_limite = fecha_asignacion + timedelta(
            days=random.randint(15, 90)
        )

        estado = random.choices(
            ["completada", "en_progreso", "pendiente", "vencida"],
            weights=[45, 25, 15, 15],
            k=1
        )[0]

        fecha_completado = None

        if estado == "completada":
            fecha_completado = fecha_asignacion + timedelta(
                days=random.randint(1, 60)
            )
            porcentaje = 100
        elif estado == "en_progreso":
            porcentaje = random.randint(10, 95)
        elif estado == "vencida":
            porcentaje = random.randint(0, 60)
        else:
            porcentaje = 0

        dias = (fecha_limite - datetime.now()).days

        documentos.append({
            "asignacion_id": asignacion_id,
            "empleado_id": empleado_id,
            "curso_id": curso_id,
            "fecha_asignacion": fecha_asignacion,
            "fecha_limite": fecha_limite,
            "fecha_completado": fecha_completado,
            "dias_para_vencimiento": dias,
            "estado": estado,
            "porcentaje_avance": porcentaje,
            "reprogramaciones": random.randint(0, 3),
            "riesgo_incumplimiento": (
                1 if estado == "vencida" else 0
            ),
            "origen": "dataset_sintetico"
        })

        existentes.add(asignacion_id)

    insertar_en_lotes(coleccion, documentos)
    print(f"[OK] Capacitaciones agregadas: {len(documentos):,}")


# 4. GENERAR EVALUACIONES


def generar_evaluaciones():
    coleccion = db.evaluaciones
    actuales = coleccion.count_documents({})
    faltantes = max(0, OBJETIVO_EVALUACIONES - actuales)

    print(
        f"\n[EVALUACIONES] Actual: {actuales:,} "
        f"| Faltan: {faltantes:,}"
    )

    existentes = obtener_ids(coleccion, "evaluacion_id")
    documentos = []

    # Las evaluaciones nuevas se relacionan con
    # capacitaciones existentes y completadas.
    asignaciones = list(db.capacitaciones.find(
        {"estado": "completada"},
        {
            "_id": 0,
            "asignacion_id": 1,
            "empleado_id": 1,
            "curso_id": 1,
            "fecha_completado": 1
        }
    ))

    if not asignaciones:
        raise ValueError(
            "No hay capacitaciones completadas para evaluar."
        )

    siguiente = 1
    indice = 0

    while len(documentos) < faltantes:
        asignacion = asignaciones[indice % len(asignaciones)]
        indice += 1

        evaluacion_id = f"EVAL-{asignacion['asignacion_id']}-{siguiente:06d}"
        siguiente += 1

        if evaluacion_id in existentes:
            continue

        calificacion = random.randint(60, 100)

        documentos.append({
            "evaluacion_id": evaluacion_id,
            "empleado_id": asignacion["empleado_id"],
            "curso_id": asignacion["curso_id"],
            "asignacion_id": asignacion["asignacion_id"],
            "calificacion": calificacion,
            "intentos": random.randint(1, 3),
            "fecha_evaluacion": (
                asignacion.get("fecha_completado") or datetime.now()
            ),
            "resultado": (
                "aprobado" if calificacion >= 70 else "reprobado"
            ),
            "origen": "dataset_sintetico"
        })

        existentes.add(evaluacion_id)

    insertar_en_lotes(coleccion, documentos)
    print(f"[OK] Evaluaciones agregadas: {len(documentos):,}")


# EJECUCION PRINCIPAL


if __name__ == "__main__":
    print("\n======================================")
    print("       GENERADOR DE DATOS TRAININGAI")
    print("======================================")

    mostrar_conteos()

    generar_empleados()
    generar_cursos()
    generar_capacitaciones()
    generar_evaluaciones()

    mostrar_conteos()

    print("\n[FINALIZADO] Proceso de generacion terminado.")
