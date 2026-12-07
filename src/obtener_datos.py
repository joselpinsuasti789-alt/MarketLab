
from pathlib import Path
import os

import pandas as pd
import yfinance as yf


# ==========================================
# CONFIGURACION DE RUTAS
# ==========================================

PROJECT_ROOT = Path(__file__).resolve().parents[1]

DATA_DIR = PROJECT_ROOT / "data"

DATA_FILE = DATA_DIR / "nvda_historico.csv"

TEMP_FILE = DATA_DIR / "nvda_historico_temporal.csv"


# ==========================================
# CONFIGURACION DE DESCARGA
# ==========================================

TICKER = "NVDA"
PERIODO = "5y"
INTERVALO = "1d"

COLUMNAS_REQUERIDAS = [
    "Date",
    "Open",
    "High",
    "Low",
    "Close",
    "Volume"
]


# ==========================================
# NORMALIZAR COLUMNAS
# ==========================================

def normalizar_columnas(datos):

    # Algunas versiones de yfinance pueden devolver
    # columnas organizadas en varios niveles.

    if isinstance(datos.columns, pd.MultiIndex):

        for nivel in range(datos.columns.nlevels):

            columnas = datos.columns.get_level_values(nivel)

            columnas_disponibles = set(columnas)

            campos_necesarios = {
                "Open",
                "High",
                "Low",
                "Close",
                "Volume"
            }

            if campos_necesarios.issubset(columnas_disponibles):

                datos.columns = columnas

                break

    return datos


# ==========================================
# DESCARGAR DATOS HISTORICOS
# ==========================================

def descargar_datos():

    print("\n===================================")
    print("      MARKETLAB - DESCARGA NVDA")
    print("===================================")

    print("\nConsultando datos de NVIDIA...")

    datos = yf.download(
        tickers=TICKER,
        period=PERIODO,
        interval=INTERVALO,
        auto_adjust=True,
        progress=False,
        multi_level_index=False,
        threads=False,
        timeout=30
    )

    # Comprobar que Yahoo Finance haya devuelto datos.

    if datos is None or datos.empty:

        raise ValueError(
            "La descarga no devolvio informacion. "
            "Comprueba tu conexion e intentalo nuevamente."
        )

    # Normalizar las columnas por seguridad.

    datos = normalizar_columnas(datos)

    # Convertir el indice de fechas en una columna.

    datos.index.name = "Date"

    datos = datos.reset_index()

    # Comprobar que existan todas las columnas requeridas.

    for columna in COLUMNAS_REQUERIDAS:

        if columna not in datos.columns:

            raise ValueError(
                f"Falta la columna necesaria: {columna}"
            )

    # Convertir las fechas al formato correspondiente.

    datos["Date"] = pd.to_datetime(
        datos["Date"],
        errors="coerce"
    )

    # Convertir los precios y el volumen a valores numericos.

    columnas_numericas = [
        "Open",
        "High",
        "Low",
        "Close",
        "Volume"
    ]

    for columna in columnas_numericas:

        datos[columna] = pd.to_numeric(
            datos[columna],
            errors="coerce"
        )

    # Eliminar registros incompletos.

    datos = datos.dropna(
        subset=COLUMNAS_REQUERIDAS
    )

    # Eliminar precios de cierre invalidos.

    datos = datos[datos["Close"] > 0]

    # Ordenar cronologicamente.

    datos = datos.sort_values("Date")

    # Eliminar fechas duplicadas.

    datos = datos.drop_duplicates(
        subset=["Date"]
    )

    datos = datos.reset_index(drop=True)

    # Verificar que queden registros validos.

    if datos.empty:

        raise ValueError(
            "No quedaron registros validos despues de la limpieza."
        )

    # Conservar unicamente las columnas del proyecto.

    datos = datos[COLUMNAS_REQUERIDAS]

    # Crear la carpeta si no existe.

    DATA_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    # Guardar primero en un archivo temporal.

    datos.to_csv(
        TEMP_FILE,
        index=False
    )

    # Comprobar que el archivo temporal tenga contenido.

    if not TEMP_FILE.exists() or TEMP_FILE.stat().st_size == 0:

        raise OSError(
            "No se pudo generar correctamente el archivo temporal."
        )

    # Reemplazar el CSV anterior solamente
    # cuando la nueva descarga haya sido validada.

    os.replace(
        TEMP_FILE,
        DATA_FILE
    )

    print("\nDescarga completada correctamente.")

    print(f"Activo: {TICKER}")

    print(f"Periodo: {PERIODO}")

    print(f"Intervalo: {INTERVALO}")

    print(f"Registros obtenidos: {len(datos)}")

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
        datos.head(5).to_string(index=False)
    )

    print(f"\nArchivo guardado en: {DATA_FILE}")

    return datos


# ==========================================
# EJECUCION PRINCIPAL
# ==========================================

def main():

    try:

        descargar_datos()

    except Exception as error:

        print("\nERROR DURANTE LA DESCARGA:")

        print(error)

        raise SystemExit(1)


if __name__ == "__main__":

    main()
