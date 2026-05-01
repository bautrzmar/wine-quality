import streamlit as st
from pathlib import Path
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib
from sklearn.linear_model import LogisticRegression
from sklearn.neural_network import MLPClassifier
from sklearn.model_selection import train_test_split, RandomizedSearchCV
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    ConfusionMatrixDisplay,
)

# ─────────────────────────────────────────────
# Constantes
# ─────────────────────────────────────────────
FEATURE_COLUMNS = [
    "fixed acidity",
    "volatile acidity",
    "citric acid",
    "residual sugar",
    "chlorides",
    "free sulfur dioxide",
    "total sulfur dioxide",
    "density",
    "pH",
    "sulphates",
    "alcohol",
]
TARGET_COLUMN = "quality"
DATA_FILES = ["winequality-red.csv", "winequality-white.csv"]

# Valores de ejemplo de un vino tinto de calidad alta
EXAMPLE_VALUES = {
    "fixed acidity": 7.4,
    "volatile acidity": 0.70,
    "citric acid": 0.00,
    "residual sugar": 1.9,
    "chlorides": 0.076,
    "free sulfur dioxide": 11.0,
    "total sulfur dioxide": 34.0,
    "density": 0.9978,
    "pH": 3.51,
    "sulphates": 0.56,
    "alcohol": 9.4,
}

# ─────────────────────────────────────────────
# Estilos CSS personalizados
# ─────────────────────────────────────────────
CUSTOM_CSS = """
<style>
@import url('https://fonts.googleapis.com/css2?family=Playfair+Display:wght@400;700&family=DM+Sans:wght@300;400;500&display=swap');

html, body, [class*="css"] {
    font-family: 'DM Sans', sans-serif;
}

/* Fondo principal */
.stApp {
    background: linear-gradient(135deg, #1a0a0a 0%, #2d1515 40%, #1a0a0a 100%);
    color: #f0e6d3;
}

/* Títulos con fuente elegante */
h1 {
    font-family: 'Playfair Display', serif !important;
    color: #c9a96e !important;
    letter-spacing: 1px;
    border-bottom: 1px solid rgba(201,169,110,0.3);
    padding-bottom: 0.5rem;
}

h2, h3 {
    font-family: 'Playfair Display', serif !important;
    color: #d4b896 !important;
}

/* Sidebar */
[data-testid="stSidebar"] {
    background: rgba(10, 3, 3, 0.95) !important;
    border-right: 1px solid rgba(201,169,110,0.2);
}

[data-testid="stSidebar"] * {
    color: #d4b896 !important;
}

/* Métricas en cards */
.metric-card {
    background: rgba(201,169,110,0.08);
    border: 1px solid rgba(201,169,110,0.25);
    border-radius: 12px;
    padding: 1.2rem 1rem;
    text-align: center;
    transition: transform 0.2s, box-shadow 0.2s;
}
.metric-card:hover {
    transform: translateY(-2px);
    box-shadow: 0 6px 20px rgba(201,169,110,0.15);
}
.metric-label {
    font-size: 0.75rem;
    text-transform: uppercase;
    letter-spacing: 2px;
    color: #c9a96e;
    margin-bottom: 0.4rem;
}
.metric-value {
    font-family: 'Playfair Display', serif;
    font-size: 2rem;
    color: #f0e6d3;
    font-weight: 700;
}

/* Sección separador */
.section-divider {
    border: none;
    border-top: 1px solid rgba(201,169,110,0.2);
    margin: 2rem 0;
}

/* Botón primario */
.stButton > button {
    background: linear-gradient(135deg, #8b3a3a, #c9614a) !important;
    color: #fff !important;
    border: none !important;
    border-radius: 8px !important;
    padding: 0.6rem 1.5rem !important;
    font-family: 'DM Sans', sans-serif !important;
    font-weight: 500 !important;
    letter-spacing: 0.5px !important;
    transition: opacity 0.2s !important;
}
.stButton > button:hover {
    opacity: 0.88 !important;
}

/* Botón secundario (ejemplo) */
.btn-example > button {
    background: rgba(201,169,110,0.12) !important;
    color: #c9a96e !important;
    border: 1px solid rgba(201,169,110,0.4) !important;
    border-radius: 8px !important;
}
.btn-example > button:hover {
    background: rgba(201,169,110,0.22) !important;
}

/* Inputs */
.stNumberInput input, .stSelectbox select {
    background: rgba(255,255,255,0.05) !important;
    color: #f0e6d3 !important;
    border: 1px solid rgba(201,169,110,0.3) !important;
    border-radius: 8px !important;
}

/* Success / info / warning */
.stSuccess {
    background: rgba(80,160,80,0.15) !important;
    border-left: 3px solid #6abf6a !important;
    border-radius: 8px !important;
}
.stInfo {
    background: rgba(100,140,200,0.12) !important;
    border-left: 3px solid #7aadea !important;
    border-radius: 8px !important;
}

/* Expander */
.streamlit-expanderHeader {
    color: #c9a96e !important;
}

/* Dataframe */
.stDataFrame {
    border: 1px solid rgba(201,169,110,0.2);
    border-radius: 10px;
    overflow: hidden;
}

/* Badge de calidad predicha */
.quality-badge {
    display: inline-block;
    background: linear-gradient(135deg, #8b3a3a, #c9614a);
    color: white;
    font-family: 'Playfair Display', serif;
    font-size: 2.5rem;
    font-weight: 700;
    padding: 1rem 2.5rem;
    border-radius: 12px;
    box-shadow: 0 4px 20px rgba(201,97,74,0.3);
    letter-spacing: 2px;
}
</style>
"""

# ─────────────────────────────────────────────
# Carga y entrenamiento (con caché)
# ─────────────────────────────────────────────

def read_wine_csv(path: Path) -> pd.DataFrame:
    """Lee un CSV de vino, intentando primero con separador ';' y luego ','."""
    if not path.exists():
        raise FileNotFoundError(f"No se encontró el archivo: {path}")
    df = pd.read_csv(path, sep=';')
    # FIX: verifica que el CSV se parseó correctamente (más de 1 columna)
    if df.shape[1] == 1:
        df = pd.read_csv(path, sep=',')
    return df


@st.cache_data(show_spinner=False)
def load_combined_data() -> pd.DataFrame:
    folder = Path(__file__).resolve().parent
    frames = []
    for filename in DATA_FILES:
        frames.append(read_wine_csv(folder / filename))
    combined = pd.concat(frames, ignore_index=True)
    combined = combined[FEATURE_COLUMNS + [TARGET_COLUMN]]
    return combined


@st.cache_resource(show_spinner=False)
def train_model(model_name: str):
    df = load_combined_data()
    df = df.dropna(subset=FEATURE_COLUMNS + [TARGET_COLUMN])
    X = df[FEATURE_COLUMNS].astype(float)
    y = df[TARGET_COLUMN].astype(int)

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.3, random_state=42, stratify=y
    )

    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)

    if model_name == "Logistic Regression":
        model = LogisticRegression(max_iter=10000, solver="lbfgs")
        model.fit(X_train_scaled, y_train)
        best_params = None
    else:
        mlp = MLPClassifier(max_iter=10000, random_state=42)
        param_grid = {
            "hidden_layer_sizes": [(8,), (16,), (32,), (64,)],
            "activation": ["relu", "tanh"],
            "alpha": [0.001, 0.01, 0.1],
        }
        grid_search = RandomizedSearchCV(
            mlp,
            param_grid,
            n_iter=10,
            cv=3,
            scoring="accuracy",
            n_jobs=-1,
            random_state=42,
        )
        grid_search.fit(X_train_scaled, y_train)
        model = grid_search.best_estimator_
        best_params = grid_search.best_params_

    y_pred = model.predict(X_test_scaled)
    classes = sorted(y.unique().tolist())
    cm = confusion_matrix(y_test, y_pred, labels=classes)

    metrics = {
        "accuracy": float(accuracy_score(y_test, y_pred)),
        "precision": float(precision_score(y_test, y_pred, average="weighted", zero_division=0)),
        "recall": float(recall_score(y_test, y_pred, average="weighted", zero_division=0)),
        "f1_score": float(f1_score(y_test, y_pred, average="weighted", zero_division=0)),
        "classes": classes,
    }
    if best_params is not None:
        metrics["best_params"] = best_params

    return model, scaler, X_test, y_test, y_pred, metrics, cm


# ─────────────────────────────────────────────
# Helpers de visualización
# ─────────────────────────────────────────────

def build_confusion_matrix_figure(cm, labels):
    matplotlib.rcParams.update({
        "text.color": "#f0e6d3",
        "axes.labelcolor": "#f0e6d3",
        "xtick.color": "#f0e6d3",
        "ytick.color": "#f0e6d3",
    })
    fig, ax = plt.subplots(figsize=(8, 6))
    fig.patch.set_facecolor("#1a0a0a")
    ax.set_facecolor("#1a0a0a")
    disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=labels)
    disp.plot(ax=ax, cmap="YlOrRd", colorbar=False)
    ax.set_title("Matriz de confusión", color="#c9a96e", fontsize=14, pad=14)
    plt.tight_layout()
    return fig


def render_metrics_cards(metrics: dict):
    """Muestra las métricas en tarjetas visuales."""
    labels = {"accuracy": "Exactitud", "precision": "Precisión", "recall": "Recall", "f1_score": "F1-Score"}
    cols = st.columns(4)
    for col, (key, label) in zip(cols, labels.items()):
        val = metrics.get(key, 0)
        col.markdown(
            f"""
            <div class="metric-card">
                <div class="metric-label">{label}</div>
                <div class="metric-value">{val:.1%}</div>
            </div>
            """,
            unsafe_allow_html=True,
        )


def read_uploaded_csv(uploaded_file) -> pd.DataFrame:
    """FIX: detecta separador correctamente y resetea el cursor antes del reintento."""
    df = pd.read_csv(uploaded_file, sep=';')
    if df.shape[1] == 1:
        uploaded_file.seek(0)
        df = pd.read_csv(uploaded_file, sep=',')
    return df


# ─────────────────────────────────────────────
# Secciones de la app
# ─────────────────────────────────────────────

def render_individual_prediction(model, scaler):
    st.markdown('<hr class="section-divider">', unsafe_allow_html=True)
    st.header("🍷 Predicción individual")
    st.write("Ingresa los valores de las características del vino para predecir su calidad.")

    # Botón Ejemplo — carga valores por defecto en session_state
    col_btn1, col_btn2, _ = st.columns([1, 1, 5])
    with col_btn1:
        if st.button("📋 Cargar ejemplo", key="btn_ejemplo"):
            for feat, val in EXAMPLE_VALUES.items():
                st.session_state[f"input_{feat}"] = val
    with col_btn2:
        if st.button("🗑️ Limpiar", key="btn_limpiar"):
            for feat in FEATURE_COLUMNS:
                st.session_state[f"input_{feat}"] = 0.0

    st.caption("💡 Ejemplo basado en un vino tinto real del dataset (calidad esperada: 5)")

    cols = st.columns(2)
    user_input = {}
    for i, feature in enumerate(FEATURE_COLUMNS):
        with cols[i % 2]:
            user_input[feature] = st.number_input(
                feature,
                value=float(st.session_state.get(f"input_{feature}", 0.0)),
                format="%.4f",
                step=0.1,
                key=f"input_{feature}",
            )

    st.markdown("<br>", unsafe_allow_html=True)
    if st.button("🔍 Predecir calidad", key="btn_predecir"):
        row = pd.DataFrame([user_input])[FEATURE_COLUMNS].astype(float)
        row_scaled = scaler.transform(row)
        prediction = model.predict(row_scaled)[0]
        st.markdown(
            f"""
            <div style="text-align:center; margin-top:1.5rem;">
                <p style="color:#c9a96e; font-size:0.85rem; text-transform:uppercase; letter-spacing:2px;">
                    Calidad predicha
                </p>
                <span class="quality-badge">{prediction} / 10</span>
            </div>
            """,
            unsafe_allow_html=True,
        )


def render_batch_prediction(model, scaler, labels):
    st.markdown('<hr class="section-divider">', unsafe_allow_html=True)
    st.header("📦 Predicción por lotes")
    st.write(
        "Sube un CSV con las mismas columnas de entrada para obtener predicciones. "
        "Si contiene la columna `quality`, también se calcularán métricas."
    )

    uploaded_file = st.file_uploader("Cargar archivo CSV", type=["csv"])
    if uploaded_file is None:
        return

    try:
        batch_df = read_uploaded_csv(uploaded_file)
    except Exception as exc:
        st.error(f"No se pudo leer el archivo: {exc}")
        return

    # FIX: el mensaje de advertencia ahora muestra las columnas que FALTAN, no las presentes
    missing = [col for col in FEATURE_COLUMNS if col not in batch_df.columns]
    if missing:
        st.warning(f"Columnas faltantes en el archivo: **{', '.join(missing)}**")
        return

    batch_data = batch_df[FEATURE_COLUMNS].astype(float)
    batch_scaled = scaler.transform(batch_data)
    predictions = model.predict(batch_scaled)

    result_df = batch_df.copy()
    result_df["predicted_quality"] = predictions

    st.subheader("Resultados")

    # Colores por nivel de calidad: bajo→rojo, medio→dorado, alto→verde
    def color_quality(val):
        if val <= 4:
            return "background-color: rgba(180,50,50,0.45); color: #ffcccc; font-weight: 700;"
        elif val <= 6:
            return "background-color: rgba(201,169,110,0.35); color: #f5dfa0; font-weight: 700;"
        else:
            return "background-color: rgba(60,160,80,0.40); color: #b6f0c2; font-weight: 700;"

    styled = (
        result_df.head(50)
        .style
        .map(color_quality, subset=["predicted_quality"])
        .set_properties(subset=["predicted_quality"], **{"text-align": "center", "font-size": "1rem"})
    )
    st.dataframe(styled, use_container_width=True)

    if TARGET_COLUMN in batch_df.columns:
        y_true = batch_df[TARGET_COLUMN].astype(int)
        # FIX: usar solo las clases presentes en el batch para evitar errores en la matriz
        batch_labels = sorted(set(y_true.tolist()) | set(predictions.tolist()))
        cm_batch = confusion_matrix(y_true, predictions, labels=batch_labels)
        fig = build_confusion_matrix_figure(cm_batch, batch_labels)
        st.pyplot(fig)

        batch_metrics = {
            "accuracy": float(accuracy_score(y_true, predictions)),
            "precision": float(precision_score(y_true, predictions, average="weighted", zero_division=0)),
            "recall": float(recall_score(y_true, predictions, average="weighted", zero_division=0)),
            "f1_score": float(f1_score(y_true, predictions, average="weighted", zero_division=0)),
        }
        render_metrics_cards(batch_metrics)
    else:
        st.info("El archivo no contiene la columna `quality`; solo se muestran predicciones.")


# ─────────────────────────────────────────────
# Main
# ─────────────────────────────────────────────

def main():
    st.set_page_config(
        page_title="Wine Quality Predictor",
        page_icon="🍷",
        layout="wide",
        initial_sidebar_state="expanded",
    )
    st.markdown(CUSTOM_CSS, unsafe_allow_html=True)

    # Header
    st.markdown(
        """
        <div style="text-align:center; padding: 1.5rem 0 0.5rem;">
            <h1 style="font-size:2.8rem; margin-bottom:0.2rem;">🍷 Wine Quality Predictor</h1>
            <p style="color:#a08060; font-size:1rem; margin-top:0;">
                Clasifica la calidad de vino tinto y blanco con Machine Learning
            </p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    # Sidebar
    with st.sidebar:
        st.markdown("## ⚙️ Configuración")
        model_name = st.selectbox(
            "Modelo",
            ["Logistic Regression", "Neural Network"],
        )
        st.markdown("---")
        st.markdown("### 📊 Dataset")

        try:
            df = load_combined_data()
        except FileNotFoundError as exc:
            st.error(str(exc))
            return

        st.write(f"**Filas totales:** {len(df):,}")
        st.write(f"**Clases de calidad:** {sorted(df[TARGET_COLUMN].unique())}")
        with st.expander("Ver primeras filas"):
            st.dataframe(df.head(10), use_container_width=True)

        st.markdown("---")
        st.caption("Guía basada en notebooks de cirrosis para configuración de modelos.")

    # Entrenamiento
    with st.spinner("Entrenando modelo…"):
        model, scaler, X_test, y_test, y_pred, metrics, cm = train_model(model_name)

    # Métricas
    st.subheader("📈 Métricas del modelo")
    render_metrics_cards(metrics)

    if "best_params" in metrics:
        with st.expander("Ver mejores hiperparámetros (Neural Network)"):
            st.json(metrics["best_params"])

    # Matriz de confusión
    st.markdown("<br>", unsafe_allow_html=True)
    st.subheader("🔢 Matriz de confusión")
    fig = build_confusion_matrix_figure(cm, metrics["classes"])
    st.pyplot(fig, use_container_width=True)

    # Predicción individual y por lotes
    render_individual_prediction(model, scaler)
    render_batch_prediction(model, scaler, metrics["classes"])


if __name__ == "__main__":
    main()
