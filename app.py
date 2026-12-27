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
opciones = paquete["opciones"]
nombres = list(modelos)

st.title("📦 Alerta temprana de clientes insatisfechos")
st.write("Estima el riesgo de que un cliente califique su pedido con 1 o 2 estrellas, "
         "en el momento en que lo recibe o en que se vence la fecha prometida.")

# 2. Barra lateral: modelo y umbral
st.sidebar.header("Configuración")
elegido = st.sidebar.selectbox("Modelo", nombres, index=nombres.index("LightGBM"))
umbral = st.sidebar.slider("Umbral de alarma (%)", 5, 90,
                           round(paquete["umbrales"][elegido] * 100), key=f"umbral_{elegido}",
                           help="Más bajo: detecta más clientes molestos, pero hace más llamadas de más.")

tab_simular, tab_comparar, tab_acerca = st.tabs(
    ["Simular un pedido", "Comparar modelos", "Acerca del proyecto"])

# 3. Simulador
with tab_simular:
    c1, c2, c3 = st.columns(3)
    with c1:
        st.subheader("Entrega")
        tarde = st.radio("¿Se venció la fecha prometida?", ["No", "Sí"], horizontal=True) == "Sí"
        espera = st.number_input("Días desde la compra", 0, 200, 10)
        anticipo = st.number_input("Días de anticipación con que llegó", 0, 150, 12, disabled=tarde)
        estado_cli = st.selectbox("Estado del cliente", opciones["customer_state"],
                                  index=opciones["customer_state"].index("SP"))
        estado_ven = st.selectbox("Estado del vendedor", opciones["estado_vendedor"],
                                  index=opciones["estado_vendedor"].index("SP"))
    with c2:
        st.subheader("Pedido")
        categoria = st.selectbox("Categoría", opciones["categoria"])
        n_prod = st.number_input("Número de productos", 1, 20, 1)
        n_vend = st.number_input("Número de vendedores", 1, int(n_prod), 1)
        peso = st.number_input("Peso total (gramos)", 0, 100000, 700, step=100)
        fotos = st.number_input("Fotos del producto en la tienda", 1, 20, 2)
    with c3:
        st.subheader("Pago")
        valor = st.number_input("Valor de los productos (R$)", 1.0, 15000.0, 90.0)
        flete = st.number_input("Valor del flete (R$)", 0.0, 2000.0, 18.0)
        pago = st.selectbox("Tipo de pago", opciones["tipo_pago"])
        cuotas = st.number_input("Número de cuotas", 1, 24, 1)

    # Una fila con las mismas columnas del entrenamiento
    pedido = pd.DataFrame([{
        "llego_tarde": int(tarde), "dias_espera": espera,
        "dias_anticipo": 0 if tarde else anticipo,
        "n_productos": n_prod, "n_vendedores": n_vend,
        "valor_productos": valor, "valor_flete": flete, "flete_pct": flete / valor,
        "peso_g": peso, "fotos": fotos, "cuotas": cuotas,
        "mismo_estado": int(estado_cli == estado_ven),
        "categoria": categoria, "tipo_pago": pago,
        "customer_state": estado_cli, "estado_vendedor": estado_ven}])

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
