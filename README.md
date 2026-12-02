# Прогноз цены автомобиля

Streamlit-приложение для прогноза цены можно как ввести в форму данные или же загрузить CSV. Также в приложении также есть графики из EDA и коэффициенты модели

В репо лежит файл ipynb с EDA и к нему лежит файл preprocessing.py с пайплайнами, а также сгенерированный отчет train_report.html

Также лежит файл приложения самого app.py, файл модели и пайплайна подготовки car_price_model.pickle и выводы по работе

## Ссылка на приложение 

https://mlhw1-hse-fwnkc3pqh2ghngqxagrvk4.streamlit.app/
## Как запустить

Нужен Python 3.13. Выполните команды

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
streamlit run app.py
```

Откройте http://localhost:8501 или адрес, который Streamlit напечатает в терминале.

Приложение загружает готовый пайплайн из `car_price_model.pickle`. Для вкладки "Анализ данных" нужен интернет, чтобы загрузить учебную выборку.
