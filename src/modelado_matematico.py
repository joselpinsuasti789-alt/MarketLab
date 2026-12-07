
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt


# ==========================================
# CONFIGURACION DE RUTAS
# ==========================================

PROJECT_ROOT = Path(__file__).resolve().parents[1]

RESULTS_DIR = PROJECT_ROOT / "output" / "resultados"

GRAPH_DIR = PROJECT_ROOT / "output" / "graficas"

MODEL_DIR = RESULTS_DIR / "modelado"


# ==========================================
# ARCHIVOS EXPERIMENTALES
# ==========================================

LINEAL_RAW = RESULTS_DIR / "benchmark_lineal.csv"

LINEAL_SUMMARY = RESULTS_DIR / "benchmark_lineal_resumen.csv"

CUADRATICO_RAW = RESULTS_DIR / "benchmark_cuadratico.csv"

CUADRATICO_SUMMARY = RESULTS_DIR / "benchmark_cuadratico_resumen.csv"


# ==========================================
# CONFIGURACION DE VALIDACION
# ==========================================

NUM_TAMANOS = 10

REPETICIONES = 10

COLUMNAS_LINEAL = [
    "n",
    "repeticion",
    "tiempo_promedio_ns"
]

COLUMNAS_CUADRATICO = [
    "n",
    "repeticion",
    "comparaciones_teoricas",
    "tiempo_ns"
]

COLUMNAS_RESUMEN = [
    "n",
    "tiempo_mediano_ns",
    "tiempo_minimo_ns",
    "tiempo_maximo_ns"
]


# ==========================================
# LEER Y VALIDAR ARCHIVOS
# ==========================================

def leer_csv(ruta, columnas_requeridas):

    if not ruta.exists():

        raise FileNotFoundError(
            f"No se encontro el archivo: {ruta}"
        )

    if ruta.stat().st_size == 0:

        raise ValueError(
            f"El archivo esta vacio: {ruta}"
        )

    datos = pd.read_csv(ruta)

    columnas_faltantes = (
        set(columnas_requeridas) - set(datos.columns)
    )

    if columnas_faltantes:

        raise ValueError(
            f"Faltan columnas en {ruta.name}: "
            f"{columnas_faltantes}"
        )

    if datos.empty:

        raise ValueError(
            f"No existen registros en {ruta.name}"
        )

    return datos


# ==========================================
# VALIDAR NUMEROS Y REPETICIONES
# ==========================================

def validar_mediciones(datos, columna_tiempo, nombre):

    columnas_numericas = [
        "n",
        "repeticion",
        columna_tiempo
    ]

    for columna in columnas_numericas:

        datos[columna] = pd.to_numeric(
            datos[columna],
            errors="coerce"
        )

    if datos[columnas_numericas].isna().any().any():

        raise ValueError(
            f"Existen valores invalidos en {nombre}."
        )

    # Comprobar que los tamanos sean enteros.

    if not np.allclose(
        datos["n"],
        np.round(datos["n"])
    ):

        raise ValueError(
            f"Existen tamanos no enteros en {nombre}."
        )

    datos["n"] = datos["n"].astype(int)

    datos["repeticion"] = datos["repeticion"].astype(int)

    # Comprobar que los tiempos sean positivos.

    if not (datos[columna_tiempo] > 0).all():

        raise ValueError(
            f"Existen tiempos negativos o iguales a cero en {nombre}."
        )

    if not (datos["n"] > 0).all():

        raise ValueError(
            f"Existen tamanos de entrada invalidos en {nombre}."
        )

    # Deben existir exactamente diez tamanos.

    tamanos = sorted(datos["n"].unique())

    if len(tamanos) != NUM_TAMANOS:

        raise ValueError(
            f"{nombre} no contiene exactamente "
            f"{NUM_TAMANOS} tamanos diferentes."
        )

    # Comprobar las diez repeticiones por tamano.

    for tamanio, grupo in datos.groupby("n"):

        repeticiones = sorted(
            grupo["repeticion"].tolist()
        )

        esperadas = list(
            range(1, REPETICIONES + 1)
        )

        if repeticiones != esperadas:

            raise ValueError(
                f"Repeticiones incorrectas para n={tamanio} "
                f"en {nombre}."
            )

    if len(datos) != NUM_TAMANOS * REPETICIONES:

        raise ValueError(
            f"La cantidad total de mediciones de {nombre} "
            f"no es correcta."
        )

    print(
        f"{nombre}: validado correctamente "
        f"({len(datos)} mediciones)."
    )

    return datos


# ==========================================
# COMPROBAR COMPARACIONES DE BUBBLE SORT
# ==========================================

def validar_comparaciones(datos):

    datos["comparaciones_teoricas"] = pd.to_numeric(
        datos["comparaciones_teoricas"],
        errors="coerce"
    )

    if datos["comparaciones_teoricas"].isna().any():

        raise ValueError(
            "Existen comparaciones teoricas invalidas."
        )

    esperadas = (
        datos["n"] * (datos["n"] - 1) // 2
    )

    if not (
        datos["comparaciones_teoricas"].to_numpy()
        == esperadas.to_numpy()
    ).all():

        raise ValueError(
            "Las comparaciones de Bubble Sort "
            "no coinciden con n(n-1)/2."
        )

    print(
        "Comparaciones teoricas de Bubble Sort: correctas."
    )


# ==========================================
# CALCULAR RESUMEN DESDE LAS MEDICIONES CRUDAS
# ==========================================

def calcular_resumen(datos, columna_tiempo):

    resumen = (
        datos
        .groupby("n", as_index=False)
        .agg(
            tiempo_mediano_ns=(
                columna_tiempo,
                "median"
            ),
            tiempo_minimo_ns=(
                columna_tiempo,
                "min"
            ),
            tiempo_maximo_ns=(
                columna_tiempo,
                "max"
            )
        )
    )

    return resumen


# ==========================================
# COMPARAR RESUMEN CALCULADO CON CSV EXISTENTE
# ==========================================

def validar_resumen_archivo(ruta, resumen_calculado):

    columnas = COLUMNAS_RESUMEN

    resumen_guardado = leer_csv(
        ruta,
        columnas
    )

    resumen_guardado["n"] = pd.to_numeric(
        resumen_guardado["n"],
        errors="coerce"
    )

    for columna in COLUMNAS_RESUMEN[1:]:

        resumen_guardado[columna] = pd.to_numeric(
            resumen_guardado[columna],
            errors="coerce"
        )

    if resumen_guardado.isna().any().any():

        raise ValueError(
            f"El resumen {ruta.name} contiene valores invalidos."
        )

    if resumen_guardado["n"].duplicated().any():

        raise ValueError(
            f"Hay tamanos duplicados en {ruta.name}."
        )

    if len(resumen_guardado) != NUM_TAMANOS:

        raise ValueError(
            f"El resumen {ruta.name} no contiene diez tamanos."
        )

    calculado = resumen_calculado.sort_values("n").reset_index(drop=True)

    guardado = resumen_guardado.sort_values("n").reset_index(drop=True)

    if calculado["n"].tolist() != guardado["n"].tolist():

        raise ValueError(
            f"Los tamanos no coinciden entre los datos y {ruta.name}."
        )

    for columna in COLUMNAS_RESUMEN[1:]:

        iguales = np.allclose(
            calculado[columna].to_numpy(dtype=float),
            guardado[columna].to_numpy(dtype=float),
            rtol=1e-9,
            atol=1e-6
        )

        if not iguales:

            raise ValueError(
                f"La columna {columna} no coincide "
                f"con el resumen original {ruta.name}."
            )

    print(
        f"Resumen {ruta.name}: coincide con las mediciones originales."
    )


# ==========================================
# AJUSTAR FUNCION MATEMATICA
# ==========================================

def ajustar_modelo(resumen, grado, nombre):

    x = resumen["n"].to_numpy(dtype=float)

    # Convertir nanosegundos a microsegundos.

    y = (
        resumen["tiempo_mediano_ns"]
        .to_numpy(dtype=float) / 1000
    )

    # Ajuste polinomico utilizando datos experimentales.

    coeficientes = np.polyfit(
        x,
        y,
        grado
    )

    # Calcular los tiempos estimados por el modelo.

    estimados = np.polyval(
        coeficientes,
        x
    )

    # Calcular el coeficiente de determinacion R2.

    residuos = y - estimados

    suma_residuos = np.sum(residuos ** 2)

    suma_total = np.sum(
        (y - np.mean(y)) ** 2
    )

    if suma_total == 0:

        r2 = float("nan")

    else:

        r2 = 1 - (
            suma_residuos / suma_total
        )

    # Calcular la raiz del error cuadratico medio.

    rmse = np.sqrt(
        np.mean(residuos ** 2)
    )

    # Crear puntos para dibujar la curva.

    x_curva = np.linspace(
        x.min(),
        x.max(),
        300
    )

    y_curva = np.polyval(
        coeficientes,
        x_curva
    )

    # Preparar los resultados experimentales.

    puntos = pd.DataFrame({

        "n": x.astype(int),

        "tiempo_mediano_ns": (
            resumen["tiempo_mediano_ns"].to_numpy()
        ),

        "tiempo_mediano_us": y,

        "tiempo_estimado_us": estimados,

        "residuo_us": residuos

    })

    return {

        "nombre": nombre,

        "grado": grado,

        "coeficientes": coeficientes,

        "r2": r2,

        "rmse": rmse,

        "puntos": puntos,

        "x_curva": x_curva,

        "y_curva": y_curva

    }


# ==========================================
# FORMATEAR ECUACIONES
# ==========================================

def formato_numero(valor):

    return f"{valor:.10g}"


def formato_termino(valor, variable=""):

    signo = "+" if valor >= 0 else "-"

    return (
        f" {signo} {formato_numero(abs(valor))}"
        f"{variable}"
    )


def obtener_ecuacion(modelo):

    coeficientes = modelo["coeficientes"]

    if modelo["grado"] == 1:

        pendiente, intercepto = coeficientes

        ecuacion = (
            f"t(n) = {formato_numero(pendiente)}*n"
            f"{formato_termino(intercepto)}"
        )

    else:

        a, b, c = coeficientes

        ecuacion = (
            f"t(n) = {formato_numero(a)}*n^2"
            f"{formato_termino(b, '*n')}"
            f"{formato_termino(c)}"
        )

    return ecuacion + " (microsegundos)"


# ==========================================
# GENERAR GRAFICAS
# ==========================================

def generar_grafica(
    modelo,
    mediciones,
    columna_tiempo,
    nombre_archivo,
    titulo
):

    GRAPH_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    ruta = GRAPH_DIR / nombre_archivo

    plt.figure(figsize=(11, 6))

    # Mostrar las cien mediciones individuales.

    tiempos_us = (
        mediciones[columna_tiempo].to_numpy(dtype=float) / 1000
    )

    plt.scatter(
        mediciones["n"],
        tiempos_us,
        alpha=0.35,
        s=24,
        label="Mediciones individuales"
    )

    # Mostrar las medianas de cada tamano.

    plt.scatter(
        modelo["puntos"]["n"],
        modelo["puntos"]["tiempo_mediano_us"],
        s=45,
        label="Medianas experimentales"
    )

    # Dibujar la curva de ajuste.

    plt.plot(
        modelo["x_curva"],
        modelo["y_curva"],
        linewidth=2,
        label=(
            f"Ajuste matematico - R² = "
            f"{modelo['r2']:.6f}"
        )
    )

    plt.title(titulo)

    plt.xlabel("Cantidad de elementos (n)")

    plt.ylabel("Tiempo de ejecucion (microsegundos)")

    plt.grid(True, alpha=0.3)

    plt.legend()

    plt.tight_layout()

    plt.savefig(
        ruta,
        dpi=160
    )

    plt.close()

    print(f"Grafica guardada: {ruta}")


# ==========================================
# GUARDAR RESULTADOS DEL MODELADO
# ==========================================

def guardar_resultados(modelos):

    MODEL_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    filas_resumen = []

    lineal = modelos["lineal"]

    cuadratico = modelos["cuadratico"]

    # Guardar puntos y estimaciones del modelo lineal.

    lineal["puntos"].to_csv(
        MODEL_DIR / "datos_ajuste_lineal.csv",
        index=False,
        encoding="utf-8-sig"
    )

    # Guardar puntos y estimaciones del modelo cuadratico.

    cuadratico["puntos"].to_csv(
        MODEL_DIR / "datos_ajuste_cuadratico.csv",
        index=False,
        encoding="utf-8-sig"
    )

    # Preparar coeficientes del modelo lineal.

    m, b = lineal["coeficientes"]

    filas_resumen.append({

        "modelo": "Lineal - Busqueda secuencial",

        "grado": 1,

        "coef_a": np.nan,

        "coef_b": m,

        "coef_c": b,

        "ecuacion": obtener_ecuacion(lineal),

        "r2": lineal["r2"],

        "rmse_us": lineal["rmse"],

        "cantidad_puntos": len(lineal["puntos"])

    })

    # Preparar coeficientes del modelo cuadratico.

    a, b, c = cuadratico["coeficientes"]

    filas_resumen.append({

        "modelo": "Cuadratico - Bubble Sort",

        "grado": 2,

        "coef_a": a,

        "coef_b": b,

        "coef_c": c,

        "ecuacion": obtener_ecuacion(cuadratico),

        "r2": cuadratico["r2"],

        "rmse_us": cuadratico["rmse"],

        "cantidad_puntos": len(cuadratico["puntos"])

    })

    resumen_modelos = pd.DataFrame(filas_resumen)

    resumen_modelos.to_csv(
        MODEL_DIR / "resumen_modelos.csv",
        index=False,
        encoding="utf-8-sig"
    )

    # Crear un archivo de texto legible para el equipo.

    with open(
        MODEL_DIR / "ecuaciones_modelos.txt",
        "w",
        encoding="utf-8"
    ) as archivo:

        archivo.write("MARKETLAB - RESULTADOS DEL MODELADO MATEMATICO\n")

        archivo.write("=" * 55 + "\n\n")

        archivo.write(
            "Los ajustes utilizan las medianas de las diez "
            "mediciones por tamano.\n"
        )

        archivo.write(
            "La unidad del tiempo es el microsegundo (us).\n\n"
        )

        for modelo in modelos.values():

            archivo.write(
                modelo["nombre"] + "\n"
            )

            archivo.write(
                obtener_ecuacion(modelo) + "\n"
            )

            archivo.write(
                f"R2: {modelo['r2']:.8f}\n"
            )

            archivo.write(
                f"RMSE: {modelo['rmse']:.8f} us\n\n"
            )

        archivo.write(
            "NOTA: Las ecuaciones son ajustes empiricos "
            "sobre los tamanos de entrada medidos. "
            "No deben interpretarse como predicciones "
            "garantizadas fuera del intervalo experimental.\n"
        )

    print("\nResultados matematicos guardados en:")

    print(MODEL_DIR)


# ==========================================
# EJECUCION PRINCIPAL
# ==========================================

def main():

    print("\n========================================")

    print("      MARKETLAB - MODELADO MATEMATICO")

    print("========================================")

    try:

        # 1. Leer los cuatro archivos originales.

        lineal = leer_csv(
            LINEAL_RAW,
            COLUMNAS_LINEAL
        )

        lineal_resumen_archivo = leer_csv(
            LINEAL_SUMMARY,
            COLUMNAS_RESUMEN
        )

        cuadratico = leer_csv(
            CUADRATICO_RAW,
            COLUMNAS_CUADRATICO
        )

        cuadratico_resumen_archivo = leer_csv(
            CUADRATICO_SUMMARY,
            COLUMNAS_RESUMEN + ["comparaciones_teoricas"]
        )

        # 2. Validar las mediciones originales.

        lineal = validar_mediciones(
            lineal,
            "tiempo_promedio_ns",
            "Benchmark lineal"
        )

        cuadratico = validar_mediciones(
            cuadratico,
            "tiempo_ns",
            "Benchmark cuadratico"
        )

        # 3. Validar comparaciones teoricas.

        validar_comparaciones(cuadratico)

        # 4. Comprobar que ambos experimentos utilizaron
        # los mismos tamanos de entrada.

        tamanos_lineales = sorted(lineal["n"].unique())

        tamanos_cuadraticos = sorted(cuadratico["n"].unique())

        if tamanos_lineales != tamanos_cuadraticos:

            raise ValueError(
                "Los benchmarks no utilizaron "
                "los mismos tamanos de entrada."
            )

        # 5. Calcular nuevamente las medianas
        # a partir de los datos originales.

        resumen_lineal = calcular_resumen(
            lineal,
            "tiempo_promedio_ns"
        )

        resumen_cuadratico = calcular_resumen(
            cuadratico,
            "tiempo_ns"
        )

        # 6. Comparar los resultados con los resumenes existentes.

        validar_resumen_archivo(
            LINEAL_SUMMARY,
            resumen_lineal
        )

        validar_resumen_archivo(
            CUADRATICO_SUMMARY,
            resumen_cuadratico
        )

        # 7. Ajustar los modelos matematicos.

        print("\nCalculando ajuste lineal...")

        modelo_lineal = ajustar_modelo(
            resumen_lineal,
            grado=1,
            nombre="Modelo lineal - Busqueda secuencial"
        )

        print("\nCalculando ajuste cuadratico...")

        modelo_cuadratico = ajustar_modelo(
            resumen_cuadratico,
            grado=2,
            nombre="Modelo cuadratico - Bubble Sort"
        )

        modelos = {

            "lineal": modelo_lineal,

            "cuadratico": modelo_cuadratico

        }

        # 8. Generar las graficas.

        generar_grafica(
            modelo_lineal,
            lineal,
            "tiempo_promedio_ns",
            "ajuste_lineal.png",
            "Ajuste lineal - Busqueda secuencial"
        )

        generar_grafica(
            modelo_cuadratico,
            cuadratico,
            "tiempo_ns",
            "ajuste_cuadratico.png",
            "Ajuste cuadratico - Bubble Sort"
        )

        # 9. Guardar ecuaciones y resultados.

        guardar_resultados(modelos)

        # 10. Mostrar las ecuaciones.

        print("\n========================================")

        print("       ECUACIONES OBTENIDAS")

        print("========================================")

        for modelo in modelos.values():

            print("\n", modelo["nombre"])

            print("Ecuacion:", obtener_ecuacion(modelo))

            print(f"R2: {modelo['r2']:.8f}")

            print(f"RMSE: {modelo['rmse']:.8f} us")

        print("\nModelado matematico completado.")

        print(
            "\nLos cuatro archivos originales "
            "de los benchmarks no fueron modificados."
        )

    except (FileNotFoundError, ValueError, OSError) as error:

        print(f"\nError: {error}")

        raise SystemExit(1)

    except Exception as error:

        print(f"\nError inesperado: {error}")

        raise SystemExit(1)


if __name__ == "__main__":

    main()
