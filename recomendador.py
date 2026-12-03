
# ==========================================
# ALUMNO: Ricardo Lopez
# NC: 0085
# EJERCICIO No. 32
# SEGMENTACION DE SERVIDORES EN LA NUBE POR CARGA
# ==========================================

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans
import os

# ==========================================
# 1. CREAR CARPETA DE DATOS
# ==========================================

os.makedirs("datos", exist_ok=True)

# ==========================================
# 2. DATOS DE SERVIDORES
# ==========================================

datos_servidores = {
    "Server_ID": [f"SRV-{i:03d}" for i in range(1, 13)],

    "Uso_CPU_Pct": [
        12, 15, 10, 18, 92, 96,
        90, 98, 50, 55, 48, 58
    ],

    "Uso_RAM_GB": [
        4, 6, 4, 8, 60, 64,
        58, 62, 24, 28, 22, 30
    ],

    "Rol_Servidor": [
        "Inactivo", "Backup", "Pruebas", "Inactivo",
        "Base Datos", "IA Training", "Base Datos",
        "IA Training", "Web App", "API Rest",
        "Microservicio", "Web App"
    ]
}

df = pd.DataFrame(datos_servidores)

# Guardar datos originales en CSV
df.to_csv("datos/servidores_nube.csv", index=False)

print("--- DATOS ORIGINALES DE SERVIDORES ---")
print(df.head(12))

# ==========================================
# 3. SELECCIONAR VARIABLES NUMERICAS
# ==========================================

X = df[["Uso_CPU_Pct", "Uso_RAM_GB"]]

# ==========================================
# 4. ESTANDARIZAR LOS DATOS
# ==========================================

scaler = StandardScaler()

X_escalado = scaler.fit_transform(X)

# ==========================================
# 5. DEFINIR LOS GRUPOS (CLUSTERS)
# ==========================================

modelo_kmeans = KMeans(
    n_clusters=3,
    random_state=42,
    n_init=10
)

# Entrenar modelo y asignar grupo a cada servidor
df["Segmento"] = modelo_kmeans.fit_predict(X_escalado)

print("\n--- SERVIDORES AGRUPADOS POR EL MODELO ---")

print(
    df[
        [
            "Server_ID",
            "Uso_CPU_Pct",
            "Uso_RAM_GB",
            "Segmento"
        ]
    ]
)

# ==========================================
# 6. RECOMENDACIONES POR SEGMENTO
# ==========================================

catalogo_recomendaciones = {
    0: "Monitoreo y optimizacion de recursos del servidor",
    1: "Asignar recursos adicionales y revisar capacidad",
    2: "Mantener rendimiento y distribuir cargas de trabajo"
}

# Asignar recomendacion a cada servidor
df["Recomendacion"] = df["Segmento"].map(
    catalogo_recomendaciones
)

print("\n--- SISTEMA DE RECOMENDACION ACTIVO ---")

for _, fila in df.iterrows():

    print(
        f"Servidor {fila['Server_ID']} "
        f"(Grupo {fila['Segmento']}) -> "
        f"Recomendacion: {fila['Recomendacion']}"
    )

# ==========================================
# 7. MOSTRAR RESULTADOS COMPLETOS
# ==========================================

print("\n--- RESULTADOS FINALES DE SERVIDORES ---")

print(
    df[
        [
            "Server_ID",
            "Uso_CPU_Pct",
            "Uso_RAM_GB",
            "Rol_Servidor",
            "Segmento",
            "Recomendacion"
        ]
    ]
)

# Guardar resultados agrupados
df.to_csv("datos/servidores_segmentados.csv", index=False)

# ==========================================
# 8. GRAFICAR SEGMENTACION DE SERVIDORES
# ==========================================

plt.figure(figsize=(9, 6))

sns.scatterplot(
    data=df,
    x="Uso_CPU_Pct",
    y="Uso_RAM_GB",
    hue="Segmento",
    palette="viridis",
    s=150
)

plt.title(
    "Segmentacion de Servidores en la Nube por Carga",
    fontsize=14
)

plt.xlabel("Uso de CPU (%)", fontsize=11)

plt.ylabel("Uso de RAM (GB)", fontsize=11)

plt.legend(title="Cluster Asignado")

plt.grid(
    True,
    linestyle="--",
    alpha=0.5
)

plt.tight_layout()

plt.show()

# ==========================================
# 9. FINALIZACION DEL PROGRAMA
# ==========================================

print("\nProcesamiento terminado correctamente.")

print("Archivos guardados en la carpeta datos.")

print("------------------------------------------")
print("ALUMNO: Ricardo Lopez")
print("NC: 0085")
print("EJERCICIO No. 32")
print("FIN DEL PROGRAMA")
print("------------------------------------------")
