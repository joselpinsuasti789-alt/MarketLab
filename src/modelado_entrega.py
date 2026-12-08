
from __future__ import annotations

import re
import sys
import unicodedata
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "output" / "resultados"
GRAPH_DIR = ROOT / "output" / "graficas"
DELIVERY_DIR = RESULTS / "entrega_final"

LINEAR_FILE = RESULTS / "benchmark_lineal.csv"
QUADRATIC_FILE = RESULTS / "benchmark_cuadratico.csv"

N_ALIASES = {
    "n", "tamano", "tamanio", "tamano_entrada",
    "cantidad_elementos", "numero_elementos",
    "elementos", "input_size", "size", "datos"
}

TIME_PREFERRED = [
    "tiempo_promedio_ns",
    "tiempo_ns",
    "tiempo_ejecucion_ns",
    "duracion_ns",
    "tiempo_promedio_ms",
    "tiempo_ms",
    "tiempo_segundos",
    "time_ns",
    "time_ms",
    "elapsed_ns",
    "elapsed_time",
    "tiempo",
    "time"
]


def normalize_name(value):
    value = unicodedata.normalize(
        "NFKD", str(value)
    ).encode("ascii", "ignore").decode("ascii")

    value = value.strip().lower()
    value = re.sub(r"[^a-z0-9]+", "_", value)

    return value.strip("_")


def find_column(df, aliases):
    normalized = {
        normalize_name(column): column
        for column in df.columns
    }

    for alias in aliases:
        if alias in normalized:
            return normalized[alias]

    return None


def find_n_column(df):
    column = find_column(df, N_ALIASES)

    if column:
        return column

    for candidate in df.columns:
        name = normalize_name(candidate)

        if name.startswith("n_") or name.endswith("_n"):
            return candidate

    raise ValueError(
        "No se encontró la columna del tamaño de entrada (n). "
        f"Columnas disponibles: {list(df.columns)}"
    )


def find_time_column(df, n_col):
    normalized = {
        normalize_name(column): column
        for column in df.columns
    }

    for alias in TIME_PREFERRED:
        if alias in normalized:
            return normalized[alias]

    candidates = [
        column for column in df.columns
        if "tiempo" in normalize_name(column)
        or "time" in normalize_name(column)
    ]

    if len(candidates) == 1:
        return candidates[0]

    excluded = {
        normalize_name(n_col),
        "repeticion",
        "iteracion",
        "iteration",
        "repeat",
        "rep"
    }

    numeric_candidates = []

    for column in df.columns:
        name = normalize_name(column)

        if name in excluded or "comparacion" in name:
            continue

        converted = pd.to_numeric(
            df[column],
            errors="coerce"
        )

        if converted.notna().all():
            numeric_candidates.append(column)

    if len(numeric_candidates) == 1:
        return numeric_candidates[0]

    raise ValueError(
        "No se pudo identificar la columna de tiempo. "
        f"Columnas disponibles: {list(df.columns)}"
    )


def load_experiment(path, degree, label):
    if not path.is_file():
        raise FileNotFoundError(
            f"No se encontró el archivo: {path}"
        )

    df = pd.read_csv(path)

    if df.empty:
        raise ValueError(
            f"El archivo está vacío: {path.name}"
        )

    n_col = find_n_column(df)
    time_col = find_time_column(df, n_col)

    df = df.copy()

    df[n_col] = pd.to_numeric(
        df[n_col],
        errors="coerce"
    )

    df[time_col] = pd.to_numeric(
        df[time_col],
        errors="coerce"
    )

    df = df.dropna(
        subset=[n_col, time_col]
    )

    if df.empty:
        raise ValueError(
            f"No existen mediciones válidas en {path.name}"
        )

    if (df[time_col] <= 0).any():
        raise ValueError(
            f"Hay tiempos no positivos en {path.name}"
        )

    if (df[n_col] <= 0).any():
        raise ValueError(
            f"Hay tamaños de entrada no positivos en {path.name}"
        )

    comparison_col = next(
        (
            column for column in df.columns
            if "comparacion" in normalize_name(column)
            or "comparison" in normalize_name(column)
        ),
        None
    )

    if degree == 2 and comparison_col is not None:
        observed = pd.to_numeric(
            df[comparison_col],
            errors="coerce"
        )

        expected = df[n_col] * (df[n_col] - 1) / 2

        if observed.isna().any() or not np.allclose(
            observed.to_numpy(dtype=float),
            expected.to_numpy(dtype=float)
        ):
            raise ValueError(
                "Las comparaciones de Bubble Sort no coinciden "
                "con la fórmula n(n-1)/2."
            )

    counts = df.groupby(n_col)[time_col].count().sort_index()

    if len(counts) < 3:
        raise ValueError(
            f"{path.name} necesita al menos tres tamaños diferentes."
        )

    if not (counts == 10).all():
        detail = ", ".join(
            f"n={int(n)}: {int(count)}"
            for n, count in counts.items()
        )

        raise ValueError(
            "Se esperaban diez repeticiones por tamaño. "
            f"Resultados: {detail}"
        )

    if len(df) != 100:
        raise ValueError(
            f"Se esperaban 100 mediciones en {path.name}; "
            f"se encontraron {len(df)}."
        )

    df = df.sort_values(n_col).reset_index(drop=True)

    return df, n_col, time_col


def calculate_fit(df, n_col, time_col, degree, label):
    grouped = (
        df.groupby(n_col)[time_col]
        .median()
        .sort_index()
    )

    x = grouped.index.to_numpy(dtype=float)
    y = grouped.to_numpy(dtype=float)

    if len(x) <= degree:
        raise ValueError(
            "No hay suficientes tamaños para realizar el ajuste."
        )

    coefficients = np.polyfit(x, y, degree)

    predicted = np.polyval(coefficients, x)

    residuals = y - predicted

    sse = float(np.sum(residuals ** 2))
    sst = float(np.sum((y - np.mean(y)) ** 2))

    if sst > 0:
        r2 = 1.0 - sse / sst
    else:
        r2 = 1.0 if sse == 0 else float("nan")

    rmse = float(
        np.sqrt(np.mean(residuals ** 2))
    )

    return {
        "label": label,
        "degree": degree,
        "x": x,
        "y": y,
        "predicted": predicted,
        "coefficients": coefficients,
        "r2": r2,
        "rmse": rmse,
        "n_min": float(np.min(x)),
        "n_max": float(np.max(x)),
        "measurements": len(df),
        "sizes": len(x),
        "repetitions_per_size": 10,
    }


def format_equation(result):
    c = result["coefficients"]

    if result["degree"] == 1:
        return (
            f"t(n) = {c[0]:.12g}n + {c[1]:.12g}"
        )

    return (
        f"t(n) = {c[0]:.12g}n² "
        f"+ {c[1]:.12g}n "
        f"+ {c[2]:.12g}"
    )


def save_fit_plot(df, n_col, time_col, result, output):
    x_grid = np.linspace(
        result["n_min"],
        result["n_max"],
        250
    )

    y_grid = np.polyval(
        result["coefficients"],
        x_grid
    )

    fig, ax = plt.subplots(figsize=(10, 6))

    ax.scatter(
        df[n_col],
        df[time_col],
        alpha=0.35,
        label="Mediciones individuales"
    )

    ax.scatter(
        result["x"],
        result["y"],
        s=48,
        label="Mediana por tamaño"
    )

    ax.plot(
        x_grid,
        y_grid,
        linewidth=2,
        label="Ajuste matemático"
    )

    ax.set_title(
        f"{result['label']} - modelo de grado {result['degree']}"
    )

    ax.set_xlabel("Tamaño de entrada (n)")
    ax.set_ylabel(f"Tiempo de ejecución ({time_col})")

    ax.grid(True, alpha=0.25)
    ax.legend()

    fig.tight_layout()
    fig.savefig(output, dpi=160)
    plt.close(fig)


def quadratic_details(result):
    a, b, c = result["coefficients"]

    lines = [
        "ANÁLISIS DEL MODELO CUADRÁTICO",
        "",
        format_equation(result),
        f"a = {a:.12g}; b = {b:.12g}; c = {c:.12g}"
    ]

    if a > 0:
        lines.append("Concavidad: hacia arriba")
    elif a < 0:
        lines.append("Concavidad: hacia abajo")
    else:
        lines.append("No es una parábola: a es cero.")

    if abs(a) < 1e-15:
        lines.append(
            "Vértice: no definido como parábola."
        )
        lines.append(
            "Raíces: el modelo debe tratarse como lineal."
        )

        return "\n".join(lines) + "\n"

    xv = float(-b / (2 * a))
    yv = float(np.polyval(result["coefficients"], xv))

    lines.append(
        f"Vértice: ({xv:.12g}, {yv:.12g})"
    )

    lines.append(
        f"Tipo: {'mínimo' if a > 0 else 'máximo'} matemático"
    )

    inside = (
        result["n_min"] <= xv <= result["n_max"]
    )

    lines.append(
        "¿Está dentro del intervalo medido?: "
        f"{'Sí' if inside else 'No'}"
    )

    discriminant = b**2 - 4*a*c

    lines.append(
        f"Discriminante: {discriminant:.12g}"
    )

    roots = np.roots([a, b, c])

    if discriminant >= 0:
        lines.append(
            "Raíces reales: "
            + ", ".join(
                f"{root.real:.12g}" for root in roots
            )
        )
    else:
        lines.append("Raíces reales: no tiene")
        lines.append(
            "Raíces complejas: "
            + ", ".join(f"{root}" for root in roots)
        )

    lines.append("")
    lines.append(
        "El vértice solo representa un óptimo dentro "
        "del intervalo si su coordenada n cae entre "
        "los tamaños realmente medidos."
    )

    lines.append(
        "Las raíces son soluciones algebraicas del ajuste. "
        "No deben interpretarse automáticamente como "
        "tiempos físicamente válidos."
    )

    return "\n".join(lines) + "\n"


def save_outputs(linear, quadratic):
    DELIVERY_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    GRAPH_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    for name, result in (
        ("lineal", linear),
        ("cuadratico", quadratic)
    ):
        points = pd.DataFrame({
            "n": result["x"],
            "tiempo_mediano_observado": result["y"],
            "tiempo_estimado_modelo": result["predicted"],
            "residuo": result["y"] - result["predicted"],
        })

        points.to_csv(
            DELIVERY_DIR / f"puntos_{name}.csv",
            index=False,
            encoding="utf-8-sig"
        )

    summary_rows = []

    for result in (linear, quadratic):
        row = {
            "modelo": result["label"],
            "grado": result["degree"],
            "ecuacion": format_equation(result),
            "R2": result["r2"],
            "RMSE": result["rmse"],
            "mediciones": result["measurements"],
            "tamanos": result["sizes"],
            "repeticiones_por_tamano": 10,
            "n_min": result["n_min"],
            "n_max": result["n_max"],
        }

        if result["degree"] == 1:
            row.update({
                "m": result["coefficients"][0],
                "b": result["coefficients"][1],
            })
        else:
            row.update({
                "a": result["coefficients"][0],
                "b": result["coefficients"][1],
                "c": result["coefficients"][2],
            })

        summary_rows.append(row)

    pd.DataFrame(summary_rows).to_csv(
        DELIVERY_DIR / "resumen_modelos.csv",
        index=False,
        encoding="utf-8-sig"
    )

    equations = (
        "MODELO LINEAL\n"
        + format_equation(linear)
        + f"\nR² = {linear['r2']:.12g}"
        + f"\nRMSE = {linear['rmse']:.12g}"
        + "\n\n"
        + quadratic_details(quadratic)
    )

    (
        DELIVERY_DIR / "ecuaciones_y_metricas.txt"
    ).write_text(
        equations,
        encoding="utf-8"
    )


def main():
    print("\n=== MODELADO MATEMÁTICO PARA LA ENTREGA ===")
    print(
        "Se leerán los CSV existentes. "
        "No se modificarán los benchmarks originales.\n"
    )

    try:
        GRAPH_DIR.mkdir(
            parents=True,
            exist_ok=True
        )

        linear_df, linear_n, linear_time = load_experiment(
            LINEAR_FILE,
            1,
            "Benchmark lineal O(n)"
        )

        quadratic_df, quadratic_n, quadratic_time = load_experiment(
            QUADRATIC_FILE,
            2,
            "Benchmark cuadrático O(n²)"
        )

        linear = calculate_fit(
            linear_df,
            linear_n,
            linear_time,
            1,
            "Benchmark lineal O(n)"
        )

        quadratic = calculate_fit(
            quadratic_df,
            quadratic_n,
            quadratic_time,
            2,
            "Benchmark cuadrático O(n²)"
        )

        save_fit_plot(
            linear_df,
            linear_n,
            linear_time,
            linear,
            GRAPH_DIR / "entrega_ajuste_lineal.png"
        )

        save_fit_plot(
            quadratic_df,
            quadratic_n,
            quadratic_time,
            quadratic,
            GRAPH_DIR / "entrega_ajuste_cuadratico.png"
        )

        save_outputs(linear, quadratic)

        print("VALIDACIÓN: correcta")

        print(
            f"Lineal: {linear['measurements']} mediciones, "
            f"{linear['sizes']} tamaños y 10 repeticiones."
        )

        print(
            f"Cuadrático: {quadratic['measurements']} mediciones, "
            f"{quadratic['sizes']} tamaños y 10 repeticiones."
        )

        print("\n" + format_equation(linear))
        print(f"R² = {linear['r2']:.6f}")
        print(f"RMSE = {linear['rmse']:.6f}")

        print("\n" + format_equation(quadratic))
        print(f"R² = {quadratic['r2']:.6f}")
        print(f"RMSE = {quadratic['rmse']:.6f}")

        print("\n" + quadratic_details(quadratic))

        print(
            f"\nResultados guardados en: {DELIVERY_DIR}"
        )

        print("\nProceso finalizado correctamente.")

        return 0

    except (
        FileNotFoundError,
        ValueError,
        pd.errors.ParserError
    ) as error:

        print(f"ERROR: {error}", file=sys.stderr)
        return 1

    except Exception as error:

        print(
            f"ERROR INESPERADO: {type(error).__name__}: {error}",
            file=sys.stderr
        )

        return 1


if __name__ == "__main__":
    raise SystemExit(main())
