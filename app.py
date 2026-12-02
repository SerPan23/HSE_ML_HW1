from io import BytesIO
from pathlib import Path
import pickle
from urllib.request import urlopen

import matplotlib
from matplotlib import pyplot as plt
from matplotlib.figure import Figure
from matplotlib.ticker import EngFormatter
import numpy as np
import pandas as pd
from phik.phik import phik_matrix
import seaborn as sns
import streamlit as st

from preprocessing import parse_num_from_str


matplotlib.use("Agg")

MODEL_PATH = Path(__file__).with_name("car_price_model.pickle")
TRAIN_URL = (
    "https://raw.githubusercontent.com/Murcha1990/MLDS_ML_2022"
    "/main/Hometasks/HT1/cars_train.csv"
)
INPUT_COLUMNS = [
    "name", "year", "km_driven", "fuel", "seller_type", "transmission",
    "owner", "mileage", "engine", "max_power", "torque", "seats",
]
FUELS = ["Diesel", "Petrol", "CNG", "LPG"]
OWNERS = [
    "First Owner", "Second Owner", "Third Owner", "Fourth & Above Owner", "Test Drive Car",
]
EXAMPLE_CAR = {
    "name": "Maruti Swift Dzire VDI",
    "year": 2014,
    "km_driven": 145500,
    "fuel": "Diesel",
    "seller_type": "Individual",
    "transmission": "Manual",
    "owner": "First Owner",
    "mileage": "23.4 kmpl",
    "engine": "1248 CC",
    "max_power": "74 bhp",
    "torque": "190 Nm @ 2000 rpm",
    "seats": 5,
}


@st.cache_resource
def load_model():
    with MODEL_PATH.open("rb") as file:
        return pickle.load(file)


@st.cache_data(show_spinner="Загружаем учебную выборку…")
def load_eda_data():
    with urlopen(TRAIN_URL, timeout=10) as response:
        data = pd.read_csv(response)
    data = data.drop_duplicates(subset=INPUT_COLUMNS, ignore_index=True)
    data = parse_num_from_str(data)
    medians = data.drop(columns="selling_price").median(numeric_only=True)
    return data.fillna(medians).astype({"engine": int, "seats": int})


@st.cache_data(show_spinner="Вычисляем корреляции…")
def correlation_matrices(data):
    numeric = data.select_dtypes(include="number")
    phik = phik_matrix(data, interval_cols=numeric.columns.tolist(), njobs=1, verbose=False)
    return numeric.corr(), numeric.corr(method="spearman"), phik


def predict_csv(model, data):
    if data.empty:
        raise ValueError("CSV не содержит строк для прогноза.")
    missing = [column for column in INPUT_COLUMNS if column not in data]
    if missing:
        raise ValueError(f"В CSV отсутствуют столбцы: {', '.join(missing)}.")

    features = data[INPUT_COLUMNS].copy()
    required_numbers = ["year", "km_driven"]
    features[required_numbers] = features[required_numbers].apply(pd.to_numeric, errors="coerce")
    valid = np.isfinite(features[required_numbers]).all(axis=1) & features["km_driven"].ge(0)
    if not valid.all():
        rows = ", ".join(map(str, (np.flatnonzero(~valid) + 1)[:5]))
        raise ValueError(
            f"Проверьте год и пробег в строках {rows} (нумерация с 1, без заголовка). "
            "Оба поля должны быть числами, пробег должен быть неотрицательным."
        )
    return data.assign(predicted_price=model.predict(features))


def show_csv_prediction(model):
    st.caption("Используйте заголовки из примера. Неизвестные технические значения оставьте пустыми.")
    st.download_button(
        "Скачать пример CSV",
        pd.DataFrame([EXAMPLE_CAR]).to_csv(index=False).encode("utf-8"),
        file_name="cars_example.csv",
        mime="text/csv",
        on_click="ignore",
    )
    uploaded = st.file_uploader("Загрузите файл с автомобилями", type="csv")
    if uploaded is None:
        return

    try:
        data = pd.read_csv(uploaded, encoding="utf-8-sig")
        result = predict_csv(model, data)
    except ValueError as error:
        st.error(str(error))
        return

    if "selling_price" in result:
        actual = pd.to_numeric(result["selling_price"], errors="coerce")
        valid = np.isfinite(actual) & actual.gt(0)
        if valid.any():
            error = (result.loc[valid, "predicted_price"] - actual[valid]).abs()
            hit_rate = (error <= 0.1 * actual[valid]).mean()
            st.metric("Прогнозы в пределах +-10% от фактической цены", f"{hit_rate:.1%}")
        if not valid.all():
            st.caption(f"Положительная фактическая цена указана в {valid.sum()} из {len(result)} строк.")

    st.dataframe(
        result,
        hide_index=True,
        column_config={"predicted_price": st.column_config.NumberColumn("Прогноз цены", format="localized")},
    )
    st.download_button(
        "Скачать прогнозы",
        result.to_csv(index=False).encode("utf-8-sig"),
        file_name="car_price_predictions.csv",
        mime="text/csv",
        on_click="ignore",
    )


def show_single_prediction(model):
    st.caption("Звёздочкой (*) отмечены обязательные поля.")
    with st.form("car_details"):
        name_col, year_col, km_col = st.columns([2, 1, 1])
        name = name_col.text_input("Марка, модель и комплектация *", placeholder=EXAMPLE_CAR["name"]).strip()
        year = year_col.number_input("Год выпуска *", min_value=1900, value=None, step=1)
        km = km_col.number_input("Пробег, км *", min_value=0, value=None, step=1000)

        fuel_col, seller_col, transmission_col, owner_col = st.columns(4)
        choose = "Выберите значение"
        fuel = fuel_col.selectbox("Тип топлива *", FUELS, index=None, placeholder=choose)
        seller = seller_col.selectbox(
            "Продавец *", ["Individual", "Dealer", "Trustmark Dealer"], index=None, placeholder=choose,
        )
        transmission = transmission_col.selectbox(
            "Коробка передач *", ["Manual", "Automatic"], index=None, placeholder=choose,
        )
        owner = owner_col.selectbox("Категория владельца *", OWNERS, index=None, placeholder=choose)

        left, middle, right = st.columns(3)
        mileage = left.number_input(
            "Экономичность, км/л или км/кг", min_value=0.0, value=None, step=0.1,
        )
        seats = left.number_input("Число мест", min_value=1, value=None, step=1)
        engine = middle.number_input("Объём двигателя, см³", min_value=0, value=None, step=1)
        power = middle.number_input("Мощность, bhp", min_value=0.0, value=None, step=1.0)
        torque = right.number_input("Крутящий момент, Н м", min_value=0.0, value=None)
        rpm = right.number_input(
            "Обороты при максимальном моменте, об/мин", min_value=0, value=None, step=100,
        )
        submitted = st.form_submit_button("Рассчитать цену", type="primary")

    if not submitted:
        return
    required = {
        "Название автомобиля": name or None,
        "Год выпуска": year,
        "Пробег": km,
        "Тип топлива": fuel,
        "Продавец": seller,
        "Коробка передач": transmission,
        "Категория владельца": owner,
    }
    missing = [label for label, value in required.items() if value is None]
    if missing:
        st.error(f"Заполните обязательные поля: {', '.join(missing)}.")
        return
    if torque is None and rpm is not None:
        st.error("Введите крутящий момент или очистите поле оборотов.")
        return

    torque_input = f"{torque:g} Nm" if torque is not None else None
    if rpm is not None:
        torque_input += f" @ {rpm} rpm"

    car = pd.DataFrame([{
        "name": name, "year": year, "km_driven": km, "fuel": fuel,
        "seller_type": seller, "transmission": transmission, "owner": owner,
        "mileage": mileage, "engine": engine, "max_power": power,
        "torque": torque_input, "seats": seats,
    }])
    price = model.predict(car)[0]
    st.metric("Прогнозная цена", f"{price:,.0f}".replace(",", " "))


def custom_eda_figure(data):
    figure = Figure(figsize=(16, 12))
    owner_ax, transmission_ax, mileage_ax, fuel_ax = figure.subplots(2, 2).flat

    sns.boxplot(data=data, x="selling_price", y="owner", ax=owner_ax)
    owner_ax.set_xscale("log")
    owner_ax.set_title("Целевая переменная относительно владельца")
    owner_ax.set_xlabel("Целевая переменная (selling_price)")

    sns.lineplot(
        data=data, x="year", y="selling_price", hue="transmission",
        estimator="median", errorbar=None, marker="o", ax=transmission_ax,
    )
    transmission_ax.set_title("Медиана целевой переменной относительно года и типа коробки передач")
    transmission_ax.set_ylabel("Медиана целевой переменной (selling_price)")

    for fuel in ["Petrol", "Diesel"]:
        subset = data[data["fuel"] == fuel]
        lower = subset["mileage"].quantile(0.01)
        upper = subset["mileage"].quantile(0.99)
        subset = subset[subset["mileage"].between(lower, upper)]
        sns.regplot(
            data=subset, x="mileage", y="selling_price", lowess=True, scatter=True,
            scatter_kws={"alpha": 0.08, "s": 12}, line_kws={"linewidth": 2.5},
            label=fuel, ax=mileage_ax,
        )
    mileage_ax.set_title("Связь selling_price и mileage")
    mileage_ax.set_xlabel("mileage")
    mileage_ax.legend(title="fuel")

    sns.violinplot(data=data, x="fuel", y="engine", inner="quartile", cut=0, ax=fuel_ax)
    fuel_ax.set_title("Зависимость объёма двигателя от типа топлива")
    fuel_ax.set_ylabel("Объем двигателя (engine)")

    for ax in figure.axes:
        ax.grid(alpha=0.2)
    for ax in [transmission_ax, mileage_ax]:
        ax.ticklabel_format(style="plain", axis="y")
    return figure


def correlation_figure(matrix, *, diverging):
    figure = Figure() if diverging else Figure(figsize=(10, 8))
    limits = {"vmin": -1, "vmax": 1} if diverging else {}
    sns.heatmap(matrix, annot=True, cmap="coolwarm", ax=figure.subplots(), **limits)
    return figure


@st.cache_data(show_spinner="Строим попарные графики…")
def pairplot_image(data):
    grid = sns.pairplot(data.select_dtypes(include="number"))
    for ax, column in zip(grid.axes[0], grid.x_vars):
        ax.set_title(column)
    with BytesIO() as buffer:
        try:
            grid.figure.savefig(buffer, format="png", dpi=100, bbox_inches="tight")
        finally:
            plt.close(grid.figure)
        return buffer.getvalue()


def show_eda():
    try:
        train = load_eda_data()
    except (OSError, ValueError):
        st.error("Учебная выборка сейчас недоступна. Попробуйте открыть раздел позже.")
        return

    st.subheader("Графики из задания 11")
    st.pyplot(custom_eda_figure(train))

    st.subheader("Корреляции - задания 9 и 10")
    pearson, spearman, phik = correlation_matrices(train)
    left, right = st.columns(2)
    left.subheader("Pearson")
    left.pyplot(correlation_figure(pearson, diverging=True))
    right.subheader("Spearman")
    right.pyplot(correlation_figure(spearman, diverging=True))

    _, phik_column, _ = st.columns([1, 2, 1])
    phik_column.subheader("PhiK")
    phik_column.caption("Сила связи, включая нелинейные связи и категориальные признаки.")
    phik_column.pyplot(correlation_figure(phik, diverging=False))

    st.subheader("Попарные графики - задание 8")
    st.image(pairplot_image(train), caption=f"Train - {len(train)} автомобилей", width="stretch")


def show_coefficients(model):
    names = model.named_steps["preprocessor"].get_feature_names_out()
    weights = model.named_steps["model"].coef_
    table = pd.DataFrame({"Признак": names, "Коэффициент": weights})
    table = table.sort_values("Коэффициент", key=abs, ascending=False, ignore_index=True)
    top_n = st.slider("Число признаков на графике", 5, len(table), 15)
    top = table.head(top_n).iloc[::-1]

    figure = Figure(figsize=(10, max(4, 0.3 * top_n)), layout="constrained")
    ax = figure.subplots()
    coefficient = top["Коэффициент"]
    ax.barh(top["Признак"], coefficient, color=np.where(coefficient >= 0, "C0", "C1"))
    ax.axvline(0, color="gray", linewidth=1)
    ax.set_xlabel("Коэффициент Ridge")
    ax.xaxis.set_major_formatter(EngFormatter())
    st.pyplot(figure)
    with st.expander(f"Все {len(table)} коэффициентов"):
        st.dataframe(table, hide_index=True)


def main():
    st.set_page_config(page_title="Оценка стоимости автомобиля", page_icon="🚗", layout="wide")
    st.title("Оценка стоимости автомобиля")
    page = st.radio(
        "Раздел", ["Прогноз", "Анализ данных", "Коэффициенты"],
        horizontal=True, label_visibility="collapsed",
    )
    if page == "Анализ данных":
        show_eda()
        return

    model = load_model()
    if page == "Коэффициенты":
        show_coefficients(model)
    else:
        mode = st.radio("Способ ввода", ["Один автомобиль", "Файл CSV"], horizontal=True)
        if mode == "Файл CSV":
            show_csv_prediction(model)
        else:
            show_single_prediction(model)


if __name__ == "__main__":
    main()
