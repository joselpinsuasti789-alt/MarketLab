
from __future__ import annotations

import subprocess
import sys
from pathlib import Path

import pandas as pd


ROOT = Path(__file__).resolve().parent

DATA_FILE = ROOT / "data" / "nvda_historico.csv"
RESULTS_DIR = ROOT / "output" / "resultados"
MODEL_DIR = RESULTS_DIR / "entrega_final"
GRAPH_DIR = ROOT / "output" / "graficas"

BENCHMARK_FILES = [
    "benchmark_lineal.csv",
    "benchmark_lineal_resumen.csv",
    "benchmark_cuadratico.csv",
    "benchmark_cuadratico_resumen.csv",
]


def pause():
    input("\nPresiona ENTER para volver al menú...")


def run_module(module_name, description):
    module_path = ROOT / (
        module_name.replace(".", "/") + ".py"
    )

    if not module_path.is_file():
        print(
            f"No existe el módulo: "
            f"{module_path.relative_to(ROOT)}"
        )
        return

    print(f"\nEjecutando: {description}\n")

    completed = subprocess.run(
        [sys.executable, "-m", module_name],
        cwd=ROOT,
        check=False
    )

    if completed.returncode == 0:
        print("\nProceso terminado correctamente.")
    else:
        print(
            "\nEl módulo terminó con código de salida "
            f"{completed.returncode}."
        )


def show_nvda_data():
    if not DATA_FILE.is_file():
        print("No se encuentra el histórico de NVDA.")
        return

    df = pd.read_csv(DATA_FILE)

    print("\n=== DATOS HISTÓRICOS DE NVIDIA ===")
    print(f"Registros: {len(df):,}")
    print(f"Columnas: {', '.join(df.columns.astype(str))}")

    date_col = next(
        (
            c for c in df.columns
            if str(c).strip().lower() in {"date", "fecha"}
        ),
        None
    )

    close_col = next(
        (
            c for c in df.columns
            if str(c).strip().lower() in {"close", "cierre"}
        ),
        None
    )

    volume_col = next(
        (
            c for c in df.columns
            if str(c).strip().lower() in {"volume", "volumen"}
        ),
        None
    )

    if date_col:
        dates = pd.to_datetime(
            df[date_col],
            errors="coerce"
        ).dropna()

        if not dates.empty:
            print(
                f"Periodo: {dates.min().date()} "
                f"a {dates.max().date()}"
            )

    if close_col:
        close = pd.to_numeric(
            df[close_col],
            errors="coerce"
        ).dropna()

        if not close.empty:
            print(
                f"Precio inicial: USD {close.iloc[0]:,.2f}"
            )
            print(
                f"Precio final: USD {close.iloc[-1]:,.2f}"
            )
            print(
                f"Precio mínimo: USD {close.min():,.2f}"
            )
            print(
                f"Precio máximo: USD {close.max():,.2f}"
            )

    if volume_col:
        volume = pd.to_numeric(
            df[volume_col],
            errors="coerce"
        ).dropna()

        if not volume.empty:
            print(
                f"Volumen promedio: {volume.mean():,.0f}"
            )


def show_csv(path, title):
    print(f"\n=== {title} ===")

    if not path.is_file():
        print(
            f"No encontrado: {path.relative_to(ROOT)}"
        )
        return

    try:
        df = pd.read_csv(path)

        print(f"Registros: {len(df)}")

        print(
            df.to_string(
                index=False,
                max_rows=20
            )
        )

    except Exception as error:
        print(f"No se pudo leer el CSV: {error}")


def show_benchmarks():
    for filename in (
        "benchmark_lineal_resumen.csv",
        "benchmark_cuadratico_resumen.csv"
    ):
        show_csv(
            RESULTS_DIR / filename,
            filename
        )


def show_model_report():
    equation_file = (
        MODEL_DIR / "ecuaciones_y_metricas.txt"
    )

    summary_file = (
        MODEL_DIR / "resumen_modelos.csv"
    )

    print("\n=== ECUACIONES Y ANÁLISIS ===")

    if equation_file.is_file():
        print(
            equation_file.read_text(
                encoding="utf-8"
            )
        )
    else:
        print(
            "Todavía no hay resultados finales. "
            "Ejecuta primero la opción 3."
        )

    show_csv(
        summary_file,
        "RESUMEN DE MODELOS MATEMÁTICOS"
    )


def validate_deliverables():
    print("\n=== VALIDACIÓN DE MARKETLAB ===")

    required = [
        DATA_FILE,
        *(
            RESULTS_DIR / name
            for name in BENCHMARK_FILES
        ),
        GRAPH_DIR / "precios_nvda.png",
        GRAPH_DIR / "entrega_ajuste_lineal.png",
        GRAPH_DIR / "entrega_ajuste_cuadratico.png",
        MODEL_DIR / "puntos_lineal.csv",
        MODEL_DIR / "puntos_cuadratico.csv",
        MODEL_DIR / "resumen_modelos.csv",
        MODEL_DIR / "ecuaciones_y_metricas.txt",
    ]

    missing = []

    for path in required:
        exists = path.is_file()

        print(
            f"{'OK' if exists else 'FALTA'} "
            f" {path.relative_to(ROOT)}"
        )

        if not exists:
            missing.append(path)

    if DATA_FILE.is_file():
        try:
            data = pd.read_csv(DATA_FILE)

            print(
                f"\nHistórico NVDA: {len(data)} registros"
            )

            if len(data) == 0:
                print("ADVERTENCIA: histórico vacío.")

        except Exception as error:
            print(
                f"ERROR leyendo histórico NVDA: {error}"
            )

    for name in (
        "benchmark_lineal.csv",
        "benchmark_cuadratico.csv"
    ):
        path = RESULTS_DIR / name

        if path.is_file():
            try:
                experiment = pd.read_csv(path)

                print(
                    f"{name}: {len(experiment)} mediciones"
                )

                if len(experiment) != 100:
                    print(
                        "ADVERTENCIA: se esperaban "
                        "100 mediciones."
                    )

            except Exception as error:
                print(f"ERROR leyendo {name}: {error}")

    if missing:
        print(
            f"\nFaltan {len(missing)} entregables. "
            "Ejecuta las opciones necesarias."
        )
    else:
        print(
            "\nVALIDACIÓN COMPLETA: "
            "los archivos principales están presentes."
        )


def print_menu():
    print("\n" + "=" * 58)
    print("                 MARKETLAB | NVIDIA NVDA")
    print("       Análisis histórico y rendimiento de algoritmos")
    print("=" * 58)

    print("1. Consultar datos históricos de NVIDIA")
    print("2. Generar gráfica de precios históricos")
    print("3. Calcular modelos lineal y cuadrático")
    print("4. Consultar resultados experimentales")
    print("5. Consultar ecuaciones y resultados matemáticos")
    print("6. Validar archivos de entrega")
    print("0. Salir")

    print("-" * 58)


def main():
    if not (ROOT / "src").is_dir():
        print(
            "No se encuentra la carpeta src. "
            "Ejecuta desde la carpeta principal de MarketLab."
        )
        return

    while True:
        print_menu()

        option = input(
            "Selecciona una opción: "
        ).strip()

        if option == "1":
            show_nvda_data()
            pause()

        elif option == "2":
            run_module(
                "src.analisis_bursatil",
                "análisis y gráfica histórica de NVDA"
            )
            pause()

        elif option == "3":
            run_module(
                "src.modelado_entrega",
                "ajustes lineal y cuadrático"
            )
            pause()

        elif option == "4":
            show_benchmarks()
            pause()

        elif option == "5":
            show_model_report()
            pause()

        elif option == "6":
            validate_deliverables()
            pause()

        elif option == "0":
            print(
                "MarketLab finalizado. "
                "¡Éxitos en la sustentación!"
            )
            break

        else:
            print(
                "Opción no válida. "
                "Selecciona una opción del menú."
            )


if __name__ == "__main__":
    main()
