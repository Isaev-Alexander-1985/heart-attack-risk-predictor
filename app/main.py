import pandas as pd
from fastapi import FastAPI, HTTPException, File, UploadFile
from pydantic import BaseModel, Field
from catboost import CatBoostClassifier
import os
import io
from typing import List
from pathlib import Path  # <-- 1. Импортируем pathlib

# --- 1. КОНФИГУРАЦИЯ И КОНСТАНТЫ ---

# --- 2. ДИНАМИЧЕСКОЕ ОПРЕДЕЛЕНИЕ ПУТИ К МОДЕЛИ ---
# Этот блок делает наш код переносимым. Он будет работать на любом компьютере.

# Определяем базовую директорию проекта.
# Path(__file__) -> путь к текущему файлу (app/main.py)
# .resolve() -> получает полный абсолютный путь
# .parent -> переходит на уровень выше (в папку app)
# .parent -> еще раз на уровень выше (в корень проекта heart-attack-risk-predictor)
BASE_DIR = Path(__file__).resolve().parent.parent

# Собираем полный путь к файлу модели, отталкиваясь от корня проекта
MODEL_PATH = BASE_DIR / "models" / "catboost_final_model.cbm"

# --- Списки колонок для предобработки ---
CATEGORICAL_COLUMNS = [
    'Diabetes', 'Family History', 'Smoking', 'Obesity', 'Alcohol Consumption', 'Diet',
    'Previous Heart Problems', 'Medication Use', 'Sleep Hours Per Day',
    'Physical Activity Days Per Week', 'Gender', 'Stress Level'
]

# Колонки, которые нужно удалить из тестового файла (по результатам анализа)
COLS_TO_DROP_FROM_TEST = [
    'Unnamed: 0',
    'id',  # Важно! Удаляем id только ПОСЛЕ того, как сохранили его для ответа
    'Sedentary Hours Per Day',
    'BMI',
    'Income',
    'Exercise Hours Per Week'
]


# --- 3. МОДЕЛИ ДАННЫХ (PYDANTIC) ---
# Эти модели определяют структуру входных и выходных данных для API

class PredictionResult(BaseModel):
    """Структура для одного результата предсказания."""
    id: int = Field(..., description="Идентификатор пациента из исходного файла")
    prediction_probability: float = Field(..., description="Вероятность риска сердечного приступа")


class PredictionCSVResponse(BaseModel):
    """Структура ответа для пакетного предсказания из CSV."""
    results: List[PredictionResult]
    file_name: str
    total_records: int


# --- 4. КЛАССЫ ДЛЯ БИЗНЕС-ЛОГИКИ (ООП) ---
# Разделяем логику на классы для лучшей структуры и тестируемости

class DataProcessor:
    """
    Класс, отвечающий за всю предобработку данных.
    Он не знает о модели, его задача - подготовить данные в нужном формате.
    """

    def __init__(self, categorical_cols: list, cols_to_drop: list):
        self.categorical_cols = categorical_cols
        self.cols_to_drop = cols_to_drop

    def process_csv(self, file_content: bytes) -> tuple[pd.DataFrame, pd.Series]:
        """
        Читает содержимое CSV файла, проводит очистку и предобработку.
        Возвращает обработанный DataFrame для модели и Series с id.
        """
        try:
            df = pd.read_csv(io.BytesIO(file_content))
        except Exception as e:
            raise HTTPException(status_code=400, detail=f"Ошибка чтения CSV файла: {e}")

        if 'id' not in df.columns:
            raise HTTPException(status_code=400, detail="В CSV файле отсутствует обязательная колонка 'id'.")

        ids = df['id']

        cols_to_drop_existing = [col for col in self.cols_to_drop if col in df.columns]
        X_test = df.drop(columns=cols_to_drop_existing)

        for col in self.categorical_cols:
            if col in X_test.columns:
                X_test[col] = X_test[col].astype(str)

        return X_test, ids


class HeartRiskPredictor:
    """
    Класс-обертка для модели CatBoost.
    Отвечает за загрузку модели и получение предсказаний.
    """

    def __init__(self, model_path: str):
        self.model_path = model_path
        self.model = None
        self._load_model()

    def _load_model(self):
        """Загружает модель из файла."""
        if not os.path.exists(self.model_path):
            # Выводим путь, по которому искали файл, для удобной отладки
            raise FileNotFoundError(f"Файл модели не найден! Поиск по пути: {self.model_path}")
        self.model = CatBoostClassifier()
        self.model.load_model(self.model_path)
        print("Модель CatBoost успешно загружена.")

    def predict(self, data: pd.DataFrame) -> List[float]:
        """
        Принимает обработанный DataFrame и возвращает список вероятностей.
        """
        if self.model is None:
            raise RuntimeError("Модель не загружена. Невозможно сделать предсказание.")

        predictions = self.model.predict_proba(data)[:, 1]
        return predictions.tolist()


# --- 5. ИНИЦИАЛИЗАЦИЯ ПРИЛОЖЕНИЯ FASTAPI ---

app = FastAPI(
    title="Heart Attack Risk Prediction API",
    description="Приложение для пакетного предсказания риска сердечного приступа из CSV файла.",
    version="2.0.0"
)

predictor: HeartRiskPredictor
processor: DataProcessor


@app.on_event("startup")
def startup_event():
    """
    Событие при запуске приложения:
    - Инициализирует обработчик данных
    - Инициализирует и загружает модель
    """
    global predictor, processor
    print("Запуск приложения...")
    processor = DataProcessor(
        categorical_cols=CATEGORICAL_COLUMNS,
        cols_to_drop=COLS_TO_DROP_FROM_TEST
    )
    predictor = HeartRiskPredictor(model_path=MODEL_PATH)
    print("Приложение готово к работе.")


# --- 6. ЭНДПОИНТЫ API ---

@app.get("/", summary="Корневой эндпоинт")
def read_root():
    """Проверка, что сервер работает."""
    return {"message": "Сервис активен. Используйте эндпоинт /predict_csv для предсказаний."}


@app.post("/predict_csv", response_model=PredictionCSVResponse, summary="Предсказание по CSV файлу")
async def predict_from_csv(file: UploadFile = File(..., description="Тестовый CSV файл (heart_test.csv)")):
    """
    Принимает CSV файл, выполняет предсказания для каждой строки
    и возвращает JSON с результатами.
    """
    if file.content_type != 'text/csv':
        raise HTTPException(status_code=400, detail="Неверный тип файла. Пожалуйста, загрузите CSV.")

    file_content = await file.read()

    try:
        processed_df, ids = processor.process_csv(file_content)
        predictions = predictor.predict(processed_df)

        results = [
            PredictionResult(id=int(id_val), prediction_probability=float(pred_val))
            for id_val, pred_val in zip(ids, predictions)
        ]

        return PredictionCSVResponse(
            results=results,
            file_name=file.filename,
            total_records=len(results)
        )
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Внутренняя ошибка сервера: {e}")