
from pathlib import Path
from time import perf_counter_ns

import pandas as pd


# ==========================================
# CONFIGURACION DEL PROYECTO
# ==========================================

PROJECT_ROOT = Path(__file__).resolve().parents[1]

DATA_FILE = PROJECT_ROOT / "data" / "nvda_historico.csv"

OUTPUT_DIR = PROJECT_ROOT / "output" / "resultados"

ARCHIVO_MEDICIONES = OUTPUT_DIR / "benchmark_lineal.csv"

ARCHIVO_RESUMEN = OUTPUT_DIR / "benchmark_lineal_resumen.csv"


# ==========================================
# CONFIGURACION DEL EXPERIMENTO
# ==========================================

NUM_TAMANOS = 10

REPETICIONES = 10

LLAMADAS_POR_MEDICION = 500


# ==========================================
# CARGAR LOS PRECIOS DE NVIDIA
# ==========================================

def cargar_precios():

    if not DATA_FILE.exists():

        raise FileNotFoundError(
            "No existe el archivo historico de NVIDIA."
        )

    datos = pd.read_csv(DATA_FILE)

    if "Close" not in datos.columns:

        raise ValueError(
            "El CSV no contiene la columna Close."
        )

    precios = pd.to_numeric(
        datos["Close"],
        errors="coerce"
    ).dropna()

    precios = precios.astype(float).tolist()

    if len(precios) < NUM_TAMANOS:

        raise ValueError(
            "No hay suficientes precios para realizar el experimento."
        )

    return precios


# ==========================================
# ALGORITMO DE BUSQUEDA SECUENCIAL
# ==========================================

def busqueda_secuencial(lista, objetivo):

    for indice, valor in enumerate(lista):

        if valor == objetivo:

            return indice

    return -1


# ==========================================
# GENERAR LOS TAMANOS DE ENTRADA
# ==========================================

def generar_tamanos(cantidad_datos):

    tamanos = []

    for numero in range(1, NUM_TAMANOS + 1):

        tamanio = round(
            cantidad_datos * numero / NUM_TAMANOS
        )

        tamanos.append(tamanio)

    tamanos = sorted(set(tamanos))

    if len(tamanos) != NUM_TAMANOS:

        raise ValueError(
            "No fue posible generar diez tamanos diferentes."
        )

    return tamanos


# ==========================================
# EJECUTAR LAS MEDICIONES
# ==========================================

def ejecutar_benchmark(precios):

    tamanos = generar_tamanos(len(precios))

    mediciones = []

    # El valor None no puede aparecer en nuestra lista
    # porque los precios ya fueron convertidos a numeros.
    # Esto obliga a la busqueda a recorrer toda la lista.

    objetivo = None

    print("\nIniciando benchmark lineal...")

    for tamanio in tamanos:

        datos_prueba = precios[:tamanio]

        print(
            f"\nProcesando listas de {tamanio} elementos..."
        )

        for repeticion in range(1, REPETICIONES + 1):

            inicio = perf_counter_ns()

            for _ in range(LLAMADAS_POR_MEDICION):

                resultado = busqueda_secuencial(
                    datos_prueba,
                    objetivo
                )

            final = perf_counter_ns()

            # La busqueda debe terminar sin encontrar el objetivo.

            if resultado != -1:

                raise RuntimeError(
                    "La busqueda encontro un objetivo inesperado."
                )

            tiempo_total_ns = final - inicio

            tiempo_promedio_ns = (
                tiempo_total_ns / LLAMADAS_POR_MEDICION
            )

            mediciones.append({

                "algoritmo": "Busqueda secuencial",

                "n": tamanio,

                "repeticion": repeticion,

                "llamadas_por_medicion": LLAMADAS_POR_MEDICION,

                "tiempo_total_ns": tiempo_total_ns,

                "tiempo_promedio_ns": tiempo_promedio_ns,

                "tiempo_promedio_us": tiempo_promedio_ns / 1000

            })

    return pd.DataFrame(mediciones)


# ==========================================
# GENERAR RESUMEN DE RESULTADOS
# ==========================================

def generar_resumen(mediciones):

    resumen = (
        mediciones
        .groupby("n", as_index=False)
        .agg(
            tiempo_mediano_ns=(
                "tiempo_promedio_ns",
                "median"
            ),
            tiempo_minimo_ns=(
                "tiempo_promedio_ns",
                "min"
            ),
            tiempo_maximo_ns=(
                "tiempo_promedio_ns",
                "max"
            )
        )
    )

    return resumen


# ==========================================
# GUARDAR LOS RESULTADOS
# ==========================================

def guardar_resultados(mediciones, resumen):

    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    mediciones.to_csv(
        ARCHIVO_MEDICIONES,
        index=False
    )

    resumen.to_csv(
        ARCHIVO_RESUMEN,
        index=False
    )

    print("\nArchivos generados correctamente:")

    print(f"Mediciones: {ARCHIVO_MEDICIONES}")

    print(f"Resumen: {ARCHIVO_RESUMEN}")


# ==========================================
# FUNCION PRINCIPAL
# ==========================================

def main():

    print("\n====================================")
    print("       MARKETLAB - BENCHMARK")
    print("          COMPLEJIDAD O(n)")
    print("====================================")

    try:

        precios = cargar_precios()

        print(f"\nPrecios disponibles: {len(precios)}")

        mediciones = ejecutar_benchmark(precios)

        resumen = generar_resumen(mediciones)

        guardar_resultados(
            mediciones,
            resumen
        )

        print("\nRESUMEN DE MEDICIONES:")

        print(
            resumen.to_string(index=False)
        )

        print("\nTotal de mediciones:", len(mediciones))

        print("\nBenchmark lineal completado.")

    except (FileNotFoundError, ValueError, OSError) as error:

        print(f"\nError: {error}")

        raise SystemExit(1)

    except Exception as error:

        print(f"\nError inesperado: {error}")

        raise SystemExit(1)


if __name__ == "__main__":

    main()
