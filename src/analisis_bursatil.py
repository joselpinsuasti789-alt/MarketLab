
from pathlib import Path

import pandas as pd
import matplotlib.pyplot as plt


# ==========================================
# RUTAS DEL PROYECTO
# ==========================================

PROJECT_ROOT = Path(__file__).resolve().parents[1]

DATA_FILE = PROJECT_ROOT / "data" / "nvda_historico.csv"

GRAPH_DIR = PROJECT_ROOT / "output" / "graficas"


# ==========================================
# CARGAR Y VALIDAR LOS DATOS
# ==========================================

def cargar_datos():

    if not DATA_FILE.exists():
        raise FileNotFoundError(
            "No se encontro el archivo nvda_historico.csv. "
            "Ejecuta primero obtener_datos.py."
        )

    datos = pd.read_csv(DATA_FILE)

    # Limpiar espacios en los nombres de las columnas
    datos.columns = datos.columns.str.strip()

    # Comprobar que existan las columnas necesarias
    columnas_necesarias = ["Date", "Close"]

    for columna in columnas_necesarias:
        if columna not in datos.columns:
            raise ValueError(
                f"El archivo no contiene la columna: {columna}"
            )

    # Convertir fechas y precios a sus formatos adecuados
    datos["Date"] = pd.to_datetime(
        datos["Date"],
        errors="coerce"
    )

    datos["Close"] = pd.to_numeric(
        datos["Close"],
        errors="coerce"
    )

    # Eliminar registros incompletos o inválidos
    datos = datos.dropna(subset=["Date", "Close"])

    # Eliminar precios iguales o inferiores a cero
    datos = datos[datos["Close"] > 0]

    # Ordenar los registros por fecha
    datos = datos.sort_values("Date")

    # Eliminar posibles fechas repetidas
    datos = datos.drop_duplicates(subset=["Date"])

    # Reiniciar los índices de la tabla
    datos = datos.reset_index(drop=True)

    if datos.empty:
        raise ValueError(
            "No hay datos validos para realizar el analisis."
        )

    return datos


# ==========================================
# GENERAR GRAFICA DE PRECIOS
# ==========================================

def graficar_precios(datos):

    GRAPH_DIR.mkdir(parents=True, exist_ok=True)

    ruta_grafica = GRAPH_DIR / "precios_nvda.png"

    plt.figure(figsize=(12, 6))

    plt.plot(
        datos["Date"],
        datos["Close"],
        label="Precio de cierre de NVIDIA",
        linewidth=1.5
    )

    plt.title("Evolucion historica del precio de NVIDIA (NVDA)")
    plt.xlabel("Fecha")
    plt.ylabel("Precio (USD)")

    plt.grid(True, alpha=0.3)
    plt.legend()

    plt.tight_layout()

    # Guardar la grafica
    plt.savefig(ruta_grafica, dpi=150)

    print(f"\nGrafica guardada en: {ruta_grafica}")

    plt.show()

    plt.close()


# ==========================================
# EJECUCION PRINCIPAL DEL MODULO
# ==========================================

def main():

    try:

        print("\n================================")
        print("       MARKETLAB - NVDA")
        print("================================")

        datos = cargar_datos()

        print("\nDatos cargados correctamente.")

        print(f"Cantidad de registros: {len(datos)}")

        print(
            "Fecha inicial:",
            datos["Date"].min().date()
        )

        print(
            "Fecha final:",
            datos["Date"].max().date()
        )

        print("\nPrimeros registros:")

        print(
            datos[["Date", "Close"]]
            .head()
            .to_string(index=False)
        )

        print("\nGenerando grafica de precios...")

        graficar_precios(datos)

    except (FileNotFoundError, ValueError, OSError) as error:

        print(f"\nError: {error}")

    except Exception as error:

        print(f"\nOcurrio un error inesperado: {error}")


if __name__ == "__main__":
    main()
