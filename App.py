import sys
from pathlib import Path
import streamlit as st
import numpy as np
import pandas as pd
import joblib
import tensorflow as tf

try:
    import sklearn._loss._loss as _sk_loss
    sys.modules['_loss'] = _sk_loss
except ImportError:
    pass

BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "Data"

st.set_page_config(
    page_title="Прогнозирование свойств композитов",
    page_icon="🧪",
    layout="centered"
)

# настройка для Streamlit Cloud
@st.cache_resource
def load_all_models():
    nn_model = tf.keras.models.load_model(DATA_DIR / 'tech_ratio_nn.keras')
    nn_scaler = joblib.load(DATA_DIR / 'tech_scaler.pkl')
    modulus_bundle = joblib.load(DATA_DIR / 'modulus_model.pkl')
    strength_bundle = joblib.load(DATA_DIR / 'strength_model.pkl')
    return nn_model, nn_scaler, modulus_bundle, strength_bundle

# локальная настройка приложения    
#@st.cache_resource
#def load_all_models():
#    nn_model = tf.keras.models.load_model('./Data/tech_ratio_nn.keras')
#    nn_scaler = joblib.load('./Data/tech_scaler.pkl')
#    modulus_bundle = joblib.load('./Data/modulus_model.pkl')
#    strength_bundle = joblib.load('./Data/strength_model.pkl')
#    return nn_model, nn_scaler, modulus_bundle, strength_bundle

try:
    nn_model, nn_scaler, modulus_bundle, strength_bundle = load_all_models()
except Exception as e:
    st.error(f"Ошибка при загрузке моделей: {e}")
    st.stop()

mod_options = list(modulus_bundle['pipelines'].keys())
default_mod = modulus_bundle.get('default_model')
if default_mod not in mod_options:
    default_mod = mod_options[0]

if st.session_state.get('active_modulus_model') not in mod_options:
    st.session_state['active_modulus_model'] = default_mod

str_options = list(strength_bundle['pipelines'].keys())
default_str = strength_bundle.get('default_model')
if default_str not in str_options:
    default_str = str_options[0]

if st.session_state.get('active_strength_model') not in str_options:
    st.session_state['active_strength_model'] = default_str

def init_ratio_defaults():
    st.session_state["r_h"] = 111.86
    st.session_state["r_sd"] = 1010
    st.session_state["r_rc"] = 300
    st.session_state["r_ss"] = 4.0
    st.session_state["r_sdens"] = 47

if "r_h" not in st.session_state:
    init_ratio_defaults()

def get_default_for_feat(feat_name):
    if 'Поверхностная плотность' in feat_name:
        return 380
    elif 'Потребление смолы' in feat_name:
        return 120
    elif 'Плотность нашивки' in feat_name:
        return 57
    elif 'Шаг нашивки' in feat_name:
        return 7.0
    elif 'Количество отвердителя' in feat_name:
        return 129.0
    elif 'Соотношение' in feat_name:
        return 3.5570
    return 100.0

def reset_dynamic_tab(prefix, feats):
    for i, feat in enumerate(feats):
        st.session_state[f"{prefix}_{i}"] = get_default_for_feat(feat)

def smart_number_input(feat_name, key):
    if key not in st.session_state:
        st.session_state[key] = get_default_for_feat(feat_name)
    if 'Поверхностная плотность' in feat_name:
        return st.number_input(feat_name, step=10, format="%d", key=key)
    elif 'Потребление смолы' in feat_name:
        return st.number_input(feat_name, step=5, format="%d", key=key)
    elif 'Плотность нашивки' in feat_name:
        return st.number_input(feat_name, step=1, format="%d", key=key)
    elif 'Шаг нашивки' in feat_name:
        return st.number_input(feat_name, step=0.5, format="%.1f", key=key)
    elif 'Количество отвердителя' in feat_name:
        return st.number_input(feat_name, step=1.0, format="%.2f", key=key)
    elif 'Соотношение' in feat_name:
        return st.number_input(feat_name, step=0.1, format="%.4f", key=key)
    else:
        return st.number_input(feat_name, step=1.0, format="%.2f", key=key)

st.title("🧪 Прогнозирование свойств композиционных материалов")
st.markdown("Система расчета рецептурных и механических характеристик углепластиков.")

tab_ratio, tab_modulus, tab_strength, tab_admin = st.tabs([
    "1️⃣ Соотношение матрица–наполнитель",
    "2️⃣ Модуль упругости",
    "3️⃣ Прочность при растяжении",
    "⚙️ Панель администратора"
])

# ВКЛАДКА 1: СООТНОШЕНИЕ МАТРИЦА-НАПОЛНИТЕЛЬ
with tab_ratio:
    st.subheader("Расчет соотношения «матрица–наполнитель»")
    st.caption("Активная модель: **Нейронная сеть MLP (10 нейронов, tanh, L2)**")

    c1, c2 = st.columns(2)
    with c1:
        r_hardener = st.number_input("Количество отвердителя, м.%", step=1.0, format="%.2f", key="r_h")
        r_surf = st.number_input("Поверхностная плотность, г/м²", step=10, format="%d", key="r_sd")
        r_resin = st.number_input("Потребление смолы, г/м²", step=5, format="%d", key="r_rc")
    with c2:
        r_step = st.number_input("Шаг нашивки", step=0.5, format="%.1f", key="r_ss")
        r_dens = st.number_input("Плотность нашивки", step=1, format="%d", key="r_sdens")

    b1, b2 = st.columns(2)
    with b1:
        calc_ratio = st.button("Рассчитать соотношение", type="primary", use_container_width=True, key="btn_ratio")
    with b2:
        st.button("🔄 Сбросить", on_click=init_ratio_defaults, use_container_width=True, key="rst_ratio")

    if calc_ratio:
        vals = [r_hardener, r_surf, r_resin, r_step, r_dens]
        if any(v is None or v <= 0 for v in vals):
            st.error("⚠️ Неверно заданы входные данные: все параметры должны быть строго больше нуля! Нажмите «🔄 Сбросить» или исправьте значения.")
        else:
            nn_features = [
                'Количество отвердителя, м.%',
                'Поверхностная плотность, г/м2',
                'Потребление смолы, г/м2',
                'Шаг нашивки',
                'Плотность нашивки'
            ]
            df_in = pd.DataFrame([[float(v) for v in vals]], columns=nn_features)
            ratio_pred = float(nn_model(nn_scaler.transform(df_in.values), training=False).numpy().item())

            if ratio_pred <= 0:
                st.error(f"⚠️ Неверно заданы входные данные: получено физически невозможное значение ({ratio_pred:.4f}). Нажмите «🔄 Сбросить» или скорректируйте параметры.")
            else:
                st.success("Расчет выполнен!")
                st.metric(label="Соотношение матрица–наполнитель", value=f"{ratio_pred:.4f}")
# ВКЛАДКА 2: МОДУЛЬ УПРУГОСТИ ПРИ РАСТЯЖЕНИИ
with tab_modulus:
    active_mod_name = st.session_state['active_modulus_model']
    mod_feats = modulus_bundle['features']
    st.subheader("Прогноз модуля упругости при растяжении")
    st.caption(f"Активная модель: **{active_mod_name}**")

    mod_inputs = {}
    cols = st.columns(len(mod_feats))
    for i, feat in enumerate(mod_feats):
        with cols[i]:
            mod_inputs[feat] = smart_number_input(feat, key=f"mod_{i}")

    b1, b2 = st.columns(2)
    with b1:
        calc_mod = st.button("Рассчитать модуль упругости", type="primary", use_container_width=True, key="btn_mod")
    with b2:
        st.button("🔄 Сбросить", on_click=reset_dynamic_tab, args=("mod", mod_feats), use_container_width=True, key="rst_mod")

    if calc_mod:
        vals = [mod_inputs[f] for f in mod_feats]
        if any(v is None or v <= 0 for v in vals):
            st.error("⚠️ Неверно заданы входные данные: все параметры должны быть строго больше нуля! Нажмите «🔄 Сбросить» или исправьте значения.")
        else:
            df_in = pd.DataFrame([[float(v) for v in vals]], columns=mod_feats)
            pipe = modulus_bundle['pipelines'][active_mod_name]
            modulus_pred = float(pipe.predict(df_in).item())

            if modulus_pred <= 0:
                st.error(f"⚠️ Неверно заданы входные данные: получено отрицательное значение ({modulus_pred:.2f} ГПа). Нажмите «🔄 Сбросить» или скорректируйте параметры.")
            else:
                st.success("Расчет выполнен!")
                st.metric(label="Модуль упругости при растяжении", value=f"{modulus_pred:.2f} ГПа")

# ВКЛАДКА 3: ПРОЧНОСТЬ ПРИ РАСТЯЖЕНИИ
with tab_strength:
    active_str_name = st.session_state['active_strength_model']
    str_feats = strength_bundle['features']
    st.subheader("Прогноз прочности при растяжении")
    st.caption(f"Активная модель: **{active_str_name}**")

    str_inputs = {}
    cols = st.columns(len(str_feats))
    for i, feat in enumerate(str_feats):
        with cols[i]:
            str_inputs[feat] = smart_number_input(feat, key=f"str_{i}")

    b1, b2 = st.columns(2)
    with b1:
        calc_str = st.button("Рассчитать прочность при растяжении", type="primary", use_container_width=True, key="btn_str")
    with b2:
        st.button("🔄 Сбросить", on_click=reset_dynamic_tab, args=("str", str_feats), use_container_width=True, key="rst_str")

    if calc_str:
        vals = [str_inputs[f] for f in str_feats]
        if any(v is None or v <= 0 for v in vals):
            st.error("⚠️ Неверно заданы входные данные: все параметры должны быть строго больше нуля! Нажмите «🔄 Сбросить» или исправьте значения.")
        else:
            df_in = pd.DataFrame([[float(v) for v in vals]], columns=str_feats)
            pipe = strength_bundle['pipelines'][active_str_name]
            strength_pred = float(pipe.predict(df_in).item())

            if strength_pred <= 0:
                st.error(f"⚠️ Неверно заданы входные данные: получено отрицательное значение ({strength_pred:.1f} МПа). Нажмите «🔄 Сбросить» или скорректируйте параметры.")
            else:
                st.success("Расчет выполнен!")
                st.metric(label="Прочность при растяжении", value=f"{strength_pred:.1f} МПа")
def update_mod_model():
    st.session_state['active_modulus_model'] = st.session_state['sel_mod']

def update_str_model():
    st.session_state['active_strength_model'] = st.session_state['sel_str']

# ВКЛАДКА 4: ПАНЕЛЬ АДМИНИСТРАТОРА
with tab_admin:
    st.subheader("⚙️ Управление моделями и контроль качества (MLOps)")

    try:
        expected_pass = st.secrets.get("ADMIN_PASSWORD", "")
    except Exception:
        expected_pass = ""

    if "is_admin" not in st.session_state:
        st.session_state["is_admin"] = False

    if not expected_pass:
        st.warning("Пароль администратора не настроен в секретах сервера.")
    elif not st.session_state["is_admin"]:
        admin_pass = st.text_input(
            "Введите пароль администратора и нажмите Enter:", type="password"
        )
        if admin_pass == expected_pass:
            st.session_state["is_admin"] = True
            st.rerun()
        elif admin_pass:
            st.error("Неверный пароль.")
        else:
            st.info("Введите пароль администратора и нажмите Enter для доступа к управлению моделями.")
    else:
        col_status, col_logout = st.columns([4, 1])
        with col_status:
            st.success("Режим администратора активирован")
        with col_logout:
            if st.button("Выйти"):
                st.session_state["is_admin"] = False
                st.rerun()

        st.warning(
            "⚠️ Внимание: LOO-метрики рассчитаны на малой выборке (8–14 строк, 3"
            " рецептуры) и не отражают обобщающую способность. Ошибка на"
            " независимой контрольной точке (test_row_14): Ridge = 0.37%, Voting"
            " Ensemble = 12.46%."
            " "
            "Групповая проверка LOGO (3 рецептуры): MAE = 3.58–8.11 ГПа / 605–1441 МПа"
        )
        st.divider()


        st.markdown("### 1. Настройка модели: Модуль упругости при растяжении")
        selected_mod = st.selectbox(
            "Выберите активную модель / ансамбль для пользователей:",
            options=mod_options,
            index=mod_options.index(st.session_state['active_modulus_model']),
            key="sel_mod",
            on_change=update_mod_model
        )

        df_mod_metrics = modulus_bundle['metrics']
        row_mod = df_mod_metrics[df_mod_metrics['Модель'] == selected_mod].iloc[0]

        mc1, mc2, mc3 = st.columns(3)
        mc1.metric("MAE (LOO)", f"{row_mod['MAE']:.4f}")
        mc2.metric("RMSE (LOO)", f"{row_mod['RMSE']:.4f}")
        mc3.metric("R² (LOO)", f"{row_mod['R²']:.4f}")
        st.dataframe(df_mod_metrics, use_container_width=True, hide_index=True)
        st.divider()

        st.markdown("### 2. Настройка модели: Прочность при растяжении")
        selected_str = st.selectbox(
            "Выберите активную модель / ансамбль для пользователей:",
            options=str_options,
            index=str_options.index(st.session_state['active_strength_model']),
            key="sel_str",
            on_change=update_str_model
        )

        df_str_metrics = strength_bundle['metrics']
        row_str = df_str_metrics[df_str_metrics['Модель'] == selected_str].iloc[0]

        sc1, sc2, sc3 = st.columns(3)
        sc1.metric("MAE (LOO)", f"{row_str['MAE']:.4f}")
        sc2.metric("RMSE (LOO)", f"{row_str['RMSE']:.4f}")
        sc3.metric("R² (LOO)", f"{row_str['R²']:.4f}")
        st.dataframe(df_str_metrics, use_container_width=True, hide_index=True)
        st.divider()

        st.markdown("### 3. Мониторинг нейронной сети: Соотношение матрица–наполнитель")
        st.caption("Архитектура: `Input(5) -> Dense(10, tanh, L2=0.01) -> Dense(1)` | Обучена на 14 эталонных технологических режимах с локальной аугментацией.")
        nc1, nc2, nc3 = st.columns(3)
        nc1.metric("MAE (LOO)", "0.3537")
        nc2.metric("RMSE (LOO)", "0.4943")
        nc3.metric("R² (LOO)", "0.4581")
