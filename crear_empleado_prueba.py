import os
import secrets

# Inicializar Django antes de importar los modelos
os.environ.setdefault("DJANGO_SETTINGS_MODULE", "config.settings")

import django

django.setup()

from django.contrib.auth import get_user_model
from services.mongodb.database import obtener_base_datos
from usuarios.models import PerfilEmpleado


def crear_cuenta_prueba():
    User = get_user_model()
    db = obtener_base_datos()

    numero = "TEST-001"

    empleado = db.empleados.find_one(
        {"numero_empleado": numero},
        {"_id": 0}
    )

    if not empleado:
        print("ERROR: Employee not found in MongoDB.")
        return

    if User.objects.filter(username=numero).exists():
        print("ERROR: The user account already exists.")
        return

    if PerfilEmpleado.objects.filter(numero_empleado=numero).exists():
        print("ERROR: The employee profile already exists.")
        return

    password_temporal = secrets.token_urlsafe(12)

    usuario = User.objects.create_user(
        username=numero,
        password=password_temporal,
        first_name=empleado.get("nombre", "")[:150],
        is_active=True
    )

    PerfilEmpleado.objects.create(
        usuario=usuario,
        numero_empleado=numero,
        debe_cambiar_password=True
    )

    print("\n================================")
    print("ACCOUNT CREATED SUCCESSFULLY")
    print("EMPLOYEE:", empleado.get("nombre"))
    print("USERNAME:", numero)
    print("TEMPORARY PASSWORD:", password_temporal)
    print("PASSWORD CHANGE REQUIRED: YES")
    print("================================")
    print("Keep the temporary password private.")


if __name__ == "__main__":
    crear_cuenta_prueba()