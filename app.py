import joblib
import pandas as pd
import streamlit as st

st.set_page_config(page_title="Alerta de clientes insatisfechos", page_icon="📦", layout="wide")


# 1. Cargar los modelos una sola vez
@st.cache_resource
def cargar():
    return joblib.load("modelos.joblib")


paquete = cargar()
modelos = paquete["modelos"]
ganador = paquete["ganador"]
categorias = paquete["opciones"]["categoria"]
nombres = list(modelos)

st.title("📦 Alerta temprana de clientes insatisfechos")
st.write("Estima el riesgo de que un cliente califique su pedido con 1 o 2 estrellas, "
         "en el momento en que lo recibe o en que se vence la fecha prometida.")

# 2. Barra lateral: modelo y umbral
st.sidebar.header("Configuración")
elegido = st.sidebar.selectbox("Modelo", nombres, index=nombres.index(ganador))
umbral = st.sidebar.slider("Umbral de alarma (%)", 5, 90,
                           round(paquete["umbrales"][elegido] * 100), key=f"umbral_{elegido}",
                           help="Más bajo: detecta más clientes molestos, pero hace más llamadas de más.")

tab_simular, tab_comparar, tab_acerca = st.tabs(
    ["Simular un pedido", "Comparar modelos", "Acerca del proyecto"])

# 3. Simulador
with tab_simular:
    st.subheader("Datos principales")
    c1, c2, c3, c4 = st.columns(4)
    tarde = c1.radio("¿Se venció la fecha prometida?", ["No", "Sí"], horizontal=True) == "Sí"
    espera = c2.number_input("Días desde la compra", 0, 200, 10)
    n_prod = c3.number_input("Número de productos", 1, 20, 1)
    n_vend = c4.number_input("Número de vendedores", 1, int(n_prod), 1)

    with st.expander("Datos adicionales (ya tienen valores típicos)"):
        a1, a2, a3, a4 = st.columns(4)
        anticipo = a1.number_input("Días de anticipación con que llegó", 0, 150, 12, disabled=tarde)
        mismo = a1.radio("¿Cliente y vendedor están en el mismo estado?", ["No", "Sí"],
                         horizontal=True) == "Sí"
        valor = a2.number_input("Valor de los productos (R$)", 1.0, 15000.0, 90.0)
        flete = a2.number_input("Valor del flete (R$)", 0.0, 2000.0, 18.0)
        peso = a3.number_input("Peso total (gramos)", 0, 100000, 700, step=100)
        fotos = a3.number_input("Fotos del producto en la tienda", 1, 20, 2)
        categoria = a4.selectbox("Categoría", categorias,
                                 format_func=lambda t: t.replace("_", " ").capitalize())

    # Una fila con las mismas columnas del entrenamiento
    pedido = pd.DataFrame([{
        "llego_tarde": int(tarde), "dias_espera": espera,
        "dias_anticipo": 0 if tarde else anticipo,
        "n_productos": n_prod, "n_vendedores": n_vend,
        "valor_productos": valor, "valor_flete": flete, "flete_pct": flete / valor,
        "peso_g": peso, "fotos": fotos, "mismo_estado": int(mismo),
        "categoria": categoria}])

    riesgos = {n: m.predict_proba(pedido)[0, 1] * 100 for n, m in modelos.items()}
    riesgo = riesgos[elegido]

    st.divider()
    r1, r2 = st.columns(2)
    with r1:
        st.metric(f"Riesgo de insatisfacción ({elegido})", f"{riesgo:.1f}%")
        st.progress(min(riesgo / 100, 1.0))
        if riesgo >= umbral:
            st.error("🔔 Contactar al cliente: el riesgo supera el umbral.")
        else:
            st.success("✅ Sin alarma: el riesgo está por debajo del umbral.")
    with r2:
        st.write("**Riesgo según cada modelo (%)**")
        st.bar_chart(pd.Series(riesgos, name="Riesgo (%)"), horizontal=True)

# 4. Comparación
with tab_comparar:
    tabla = pd.DataFrame(paquete["tabla"])
    st.subheader("Resultados en el conjunto de prueba")
    st.dataframe(tabla.style.format("{:.3f}"))
    metrica = st.selectbox("Métrica para graficar", ["PR-AUC", "Recall", "Precisión", "F1", "ROC-AUC"])
    st.bar_chart(tabla[metrica], horizontal=True)

# 5. Acerca
with tab_acerca:
    st.write("Proyecto académico de la Especialización en Inteligencia Artificial, CUN. "
             "La empresa es simulada y los datos son públicos: Brazilian E-Commerce, de Olist (Kaggle).")
    st.write("El modelo apoya la decisión de a quién llamar; no reemplaza el criterio "
             "del equipo de servicio al cliente.")
