
from pathlib import Path
from time import perf_counter_ns

import pandas as pd


# ==========================================
# CONFIGURACION DEL PROYECTO
# ==========================================

PROJECT_ROOT = Path(__file__).resolve().parents[1]

DATA_FILE = PROJECT_ROOT / "data" / "nvda_historico.csv"

OUTPUT_DIR = PROJECT_ROOT / "output" / "resultados"

ARCHIVO_MEDICIONES = OUTPUT_DIR / "benchmark_cuadratico.csv"

ARCHIVO_RESUMEN = OUTPUT_DIR / "benchmark_cuadratico_resumen.csv"


# ==========================================
# CONFIGURACION DEL EXPERIMENTO
# ==========================================

NUM_TAMANOS = 10

REPETICIONES = 10


# ==========================================
# CARGAR PRECIOS DE NVIDIA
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
            "No hay suficientes precios para el experimento."
        )

    return precios


# ==========================================
# ALGORITMO BUBBLE SORT
# ==========================================

def bubble_sort(lista):

    cantidad = len(lista)

    # Ciclo externo: controla las pasadas.

    for i in range(cantidad - 1):

        # Ciclo interno: compara elementos vecinos.

        for j in range(cantidad - 1 - i):

            if lista[j] > lista[j + 1]:

                lista[j], lista[j + 1] = (
                    lista[j + 1],
                    lista[j]
                )

    return lista


# ==========================================
# GENERAR TAMANOS DE ENTRADA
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
# EJECUTAR MEDICIONES
# ==========================================

def ejecutar_benchmark(precios):

    tamanos = generar_tamanos(len(precios))

    mediciones = []

    print("\nIniciando benchmark cuadratico...")

    for tamanio in tamanos:

        # Preparar una entrada descendente.
        # Esto genera un escenario de muchos intercambios.

        datos_base = sorted(
            precios[:tamanio],
            reverse=True
        )

        # Resultado esperado para comprobar el algoritmo.
        # Se calcula fuera del tiempo medido.

        resultado_esperado = sorted(datos_base)

        # Numero teorico de comparaciones de Bubble Sort.

        comparaciones = (
            tamanio * (tamanio - 1) // 2
        )

        print(
            f"\nProcesando listas de {tamanio} elementos..."
        )

        for repeticion in range(1, REPETICIONES + 1):

            # Copiar la lista antes de iniciar el cronometro.

            datos_prueba = datos_base.copy()

            inicio = perf_counter_ns()

            bubble_sort(datos_prueba)

            final = perf_counter_ns()

            tiempo_ns = final - inicio

            # Comprobar que el resultado sea correcto.

            if datos_prueba != resultado_esperado:

                raise RuntimeError(
                    "Bubble Sort genero un resultado incorrecto."
                )

            mediciones.append({

                "algoritmo": "Bubble Sort",

                "n": tamanio,

                "repeticion": repeticion,

                "comparaciones_teoricas": comparaciones,

                "tiempo_ns": tiempo_ns,

                "tiempo_us": tiempo_ns / 1000

            })

    return pd.DataFrame(mediciones)


# ==========================================
# GENERAR RESUMEN
# ==========================================

def generar_resumen(mediciones):

    resumen = (
        mediciones
        .groupby("n", as_index=False)
        .agg(
            comparaciones_teoricas=(
                "comparaciones_teoricas",
                "first"
            ),
            tiempo_mediano_ns=(
                "tiempo_ns",
                "median"
            ),
            tiempo_minimo_ns=(
                "tiempo_ns",
                "min"
            ),
            tiempo_maximo_ns=(
                "tiempo_ns",
                "max"
            )
        )
    )

    return resumen


# ==========================================
# GUARDAR RESULTADOS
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

    print("        COMPLEJIDAD O(n^2)")

    print("====================================")

    try:

        precios = cargar_precios()

        print(
            f"\nPrecios disponibles: {len(precios)}"
        )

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

        print(
            "\nTotal de mediciones:",
            len(mediciones)
        )

        print("\nBenchmark cuadratico completado.")

    except (FileNotFoundError, ValueError, OSError) as error:

        print(f"\nError: {error}")

        raise SystemExit(1)

    except Exception as error:

        print(f"\nError inesperado: {error}")

        raise SystemExit(1)


if __name__ == "__main__":

    main()
