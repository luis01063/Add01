import streamlit as st
import pandas as pd
import numpy as np
import joblib
import tensorflow as tf

st.set_page_config(
    page_title="Predicción de recompra Olist",
    page_icon="🛒",
    layout="wide"
)

st.title("Predicción de recompra de clientes")
st.write("""
**Proyecto ACA 1 - Machine Learning y redes neuronales**

**Integrantes:**
- Angy Marcela Molina Duarte
- Sergio Andres Gomez Moreno
- Luis Torres Amaya
- Edna Brigithe Bermudez Bobadilla
- Juan Sebastian Guerra Guerra
""")
st.caption("Dataset: Brazilian E-Commerce Public Dataset by Olist")

@st.cache_resource
def cargar_modelos():
    return {
        "Regresión logística": joblib.load("modelo_logistico.pkl"),
        "Árbol de decisión": joblib.load("modelo_arbol.pkl"),
        "Random Forest": joblib.load("modelo_rf.pkl"),
        "Red neuronal": tf.keras.models.load_model("modelo_nn.keras")
    }

@st.cache_resource
def cargar_preprocesador():
    return joblib.load("preprocesador_nn.pkl")

modelos = cargar_modelos()
preprocesador_nn = cargar_preprocesador()

pagina = st.sidebar.radio(
    "Navegación",
    ["Inicio", "Predicción", "Comparación"]
)

if pagina == "Inicio":

    st.header("Objetivo del proyecto")

    st.write(
        "Comparar cuatro modelos de aprendizaje automático "
        "para estimar la recompra de clientes durante los "
        "90 días posteriores a su primera compra."
    )

    st.info(
        "Los resultados son experimentales y no deben "
        "utilizarse para tomar decisiones comerciales reales."
    )

elif pagina == "Predicción":

    st.header("Simulación de recompra")

    col1, col2 = st.columns(2)

    with col1:
        cantidad = st.number_input(
            "Cantidad de artículos", min_value=1, value=1
        )

        diferentes = st.number_input(
            "Productos diferentes",
            min_value=1,
            max_value=int(cantidad),
            value=1
        )

        valor = st.number_input(
            "Valor de productos (R$)",
            min_value=0.0,
            value=100.0
        )

        pagado = st.number_input(
            "Valor pagado (R$)",
            min_value=0.0,
            value=120.0
        )

        peso = st.number_input(
            "Peso promedio (gramos)",
            min_value=0.0,
            value=500.0
        )

        largo = st.number_input(
            "Largo promedio (cm)",
            min_value=0.0,
            value=20.0
        )

    with col2:
        alto = st.number_input(
            "Alto promedio (cm)",
            min_value=0.0,
            value=10.0
        )

        ancho = st.number_input(
            "Ancho promedio (cm)",
            min_value=0.0,
            value=15.0
        )

        fotos = st.number_input(
            "Fotografías promedio",
            min_value=0.0,
            value=2.0
        )

        categorias = st.number_input(
            "Categorías diferentes",
            min_value=1,
            max_value=int(diferentes),
            value=1
        )

        estados = [
            "AC", "AL", "AM", "AP", "BA", "CE", "DF",
            "ES", "GO", "MA", "MG", "MS", "MT", "PA",
            "PB", "PE", "PI", "PR", "RJ", "RN", "RO",
            "RR", "RS", "SC", "SE", "SP", "TO"
        ]

        estado = st.selectbox("Estado del cliente", estados)

        mes = st.selectbox(
            "Mes de compra",
            list(range(1, 13))
        )

    if st.button("Ejecutar los cuatro modelos"):

        datos = pd.DataFrame([{
            "cantidad_productos": cantidad,
            "productos_diferentes": diferentes,
            "valor_productos": valor,
            "valor_pagado": pagado,
            "peso_promedio": peso,
            "largo_promedio": largo,
            "alto_promedio": alto,
            "ancho_promedio": ancho,
            "fotos_promedio": fotos,
            "categorias_diferentes": categorias,
            "customer_state": estado,
            "mes_compra": mes
        }])

        resultados = []

        for nombre in [
            "Regresión logística",
            "Árbol de decisión",
            "Random Forest"
        ]:
            prob = modelos[nombre].predict_proba(datos)[0][1]

            resultados.append({
                "Modelo": nombre,
                "Puntuación de recompra": prob,
                "Clasificación": "Sí" if prob >= 0.5 else "No"
            })

        # Preparar datos para TensorFlow
        datos_nn = preprocesador_nn.transform(datos)

        if hasattr(datos_nn, "toarray"):
            datos_nn = datos_nn.toarray()

        datos_nn = np.asarray(datos_nn, dtype="float32")

        prob_nn = float(
            modelos["Red neuronal"].predict(
                datos_nn, verbose=0
            )[0][0]
        )

        resultados.append({
            "Modelo": "Red neuronal",
            "Puntuación de recompra": prob_nn,
            "Clasificación": "Sí" if prob_nn >= 0.5 else "No"
        })

        resultados_df = pd.DataFrame(resultados)

        st.subheader("Resultados de los cuatro modelos")

        st.dataframe(
            resultados_df.style.format({
                "Puntuación de recompra": "{:.2%}"
            }),
            hide_index=True
        )

        st.bar_chart(
            resultados_df.set_index("Modelo")[
                "Puntuación de recompra"
            ]
        )

        st.caption(
            "Las puntuaciones no están calibradas. "
            "Una puntuación mayor no implica necesariamente "
            "una probabilidad real de recompra equivalente."
        )

elif pagina == "Comparación":

    st.header("Comparación de modelos")

    comparacion = pd.DataFrame({
        "Modelo": [
            "Regresión logística",
            "Árbol de decisión",
            "Random Forest",
            "Red neuronal"
        ],
        "ROC-AUC": [0.5660, 0.5422, 0.5659, 0.5536],
        "Average Precision": [0.0229, 0.0206, 0.0249, 0.0233],
        "Recall": [0.5827, 0.3780, 0.2559, 0.3661]
    })

    st.dataframe(comparacion, hide_index=True)

    metrica = st.selectbox(
        "Selecciona una métrica",
        ["ROC-AUC", "Average Precision", "Recall"]
    )

    st.bar_chart(
        comparacion.set_index("Modelo")[[metrica]]
    )

    st.info(
        "Random Forest obtuvo el mayor ROC-AUC en las "
        "evaluaciones compartidas, aunque el desempeño "
        "predictivo de los cuatro modelos es limitado."
    )
