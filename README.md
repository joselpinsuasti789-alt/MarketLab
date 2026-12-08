
# MarketLab

Proyecto académico de Precálculo — Modalidad B:
rendimiento y escalabilidad de software.

MarketLab utiliza datos históricos de NVIDIA (NVDA)
y compara dos algoritmos:

- Algoritmo lineal O(n).
- Bubble Sort O(n²).

El programa procesa las mediciones experimentales
guardadas en CSV, calcula modelos matemáticos,
genera gráficas y exporta los resultados.

## Requisitos

- Python 3.10 o superior.
- Dependencias indicadas en requirements.txt.

## Ejecutar el programa

Desde la carpeta principal del proyecto,
con el entorno virtual activado:

```powershell
python main.py
```

El menú permite:

1. Consultar los datos históricos de NVIDIA.
2. Generar la gráfica de precios.
3. Calcular los modelos matemáticos.
4. Consultar los resultados experimentales.
5. Consultar las ecuaciones.
6. Validar los archivos de entrega.

## Modelado matemático

Para ejecutar directamente el módulo:

```powershell
python -m src.modelado_entrega
```

El módulo lee los archivos originales:

- benchmark_lineal.csv
- benchmark_cuadratico.csv

Comprueba las mediciones, los tamaños y las
diez repeticiones por tamaño.

Calcula:

- Modelo lineal: t(n) = mn + b.
- Modelo cuadrático: t(n) = an² + bn + c.
- Coeficientes de los modelos.
- R² y RMSE.
- Concavidad.
- Vértice y raíces cuadráticas.

Los resultados nuevos se guardan en:

output/resultados/entrega_final/

Las gráficas nuevas se guardan en:

output/graficas/

Los CSV originales de los benchmarks no se modifican.

## Datos y experimentos

El histórico existente se encuentra en:

data/nvda_historico.csv

Para volver a descargar los datos:

```powershell
python -m src.obtener_datos
```

Para volver a ejecutar los experimentos:

```powershell
python -m src.benchmark_lineal
python -m src.benchmark_cuadratico
```

Estos últimos comandos actualizan sus respectivos
CSV. No se ejecutan automáticamente desde el menú
para conservar las mediciones existentes.

## Tecnologías

- Python
- Pandas
- NumPy
- Matplotlib
- yfinance

## Repositorio

https://github.com/joselpinsuasti789-alt/MarketLab

## Alcance académico

Los modelos representan el comportamiento observado
en los experimentos. El ajuste estadístico no sustituye
la explicación de la complejidad teórica del algoritmo.
Los datos bursátiles se utilizan con fines educativos.
