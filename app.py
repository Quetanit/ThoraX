import streamlit as st
import os
import zipfile
import tempfile
import pydicom
import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
import time
import pandas as pd
from torchvision.transforms import functional as F_resize
import io

# Настройка страницы
st.set_page_config(
    page_title="ThoraX",
    page_icon="",
    layout="wide"
)

# CSS стили
st.markdown("""
<style>
    .main-header {
        font-size: 2.5rem;
        color: #1f77b4;
        text-align: center;
        margin-bottom: 2rem;
    }
    .metric-card {
        background-color: #f0f2f6;
        padding: 15px;
        border-radius: 10px;
        margin: 10px 0;
    }
    .success-box {
        background-color: #d4edda;
        padding: 20px;
        border-radius: 10px;
        border: 1px solid #c3e6cb;
    }
    .info-box {
        background-color: #d1ecf1;
        padding: 20px;
        border-radius: 10px;
        border: 1px solid #bee5eb;
    }
</style>
""", unsafe_allow_html=True)

def setup_cuda_optimized():
    if not torch.cuda.is_available():
        return torch.device("cpu")

    device = torch.device("cuda")
    torch.backends.cudnn.benchmark = True
    torch.backends.cudnn.deterministic = False
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    torch.cuda.set_per_process_memory_fraction(0.9)

    return device

def is_dicom_file(filepath):
    """Проверяет, является ли файл DICOM без расширения по его содержимому"""
    try:
        with open(filepath, 'rb') as f:
            f.seek(128)  # Пропускаем 128 байт заголовка
            magic = f.read(4)
            return magic == b'DICM'
    except:
        return False

class CTScanDataset:
    def __init__(self, zip_path):
        self.temp_dir = tempfile.TemporaryDirectory()
        with zipfile.ZipFile(zip_path, 'r') as zip_ref:
            zip_ref.extractall(self.temp_dir.name)

        self.dicom_files = []
        self.dicom_info = []

        # Сначала ищем файлы с правильным расширением
        for root, _, files in os.walk(self.temp_dir.name):
            for file in files:
                if file.lower().endswith(('.dcm', '.dicom')):
                    full_path = os.path.join(root, file)
                    try:
                        dicom_data = pydicom.dcmread(full_path)
                        self.dicom_files.append(full_path)

                        study_uid = getattr(dicom_data, 'StudyInstanceUID', 'N/A')
                        series_uid = getattr(dicom_data, 'SeriesInstanceUID', 'N/A')
                        patient_id = getattr(dicom_data, 'PatientID', 'N/A')
                        instance_number = getattr(dicom_data, 'InstanceNumber', 'N/A')

                        self.dicom_info.append({
                            'path': full_path,
                            'study_uid': str(study_uid),
                            'series_uid': str(series_uid),
                            'patient_id': str(patient_id),
                            'instance_number': str(instance_number)
                        })
                    except Exception as e:
                        continue

        # Если не нашли файлов с правильным расширением, проверяем все файлы
        if len(self.dicom_files) == 0:
            st.info(
                "Файлы с расширением .dcm/.dicom не найдены. Проверяю все файлы на принадлежность к DICOM формату...")

            for root, _, files in os.walk(self.temp_dir.name):
                for file in files:
                    full_path = os.path.join(root, file)
                    # Пропускаем файлы с уже известным расширением
                    if not file.lower().endswith(
                            ('.dcm', '.dicom', '.zip', '.rar', '.tar', '.gz', '.pdf', '.txt', '.csv')):
                        if is_dicom_file(full_path):
                            try:
                                dicom_data = pydicom.dcmread(full_path)
                                self.dicom_files.append(full_path)

                                study_uid = getattr(dicom_data, 'StudyInstanceUID', 'N/A')
                                series_uid = getattr(dicom_data, 'SeriesInstanceUID', 'N/A')
                                patient_id = getattr(dicom_data, 'PatientID', 'N/A')
                                instance_number = getattr(dicom_data, 'InstanceNumber', 'N/A')

                                self.dicom_info.append({
                                    'path': full_path,
                                    'study_uid': str(study_uid),
                                    'series_uid': str(series_uid),
                                    'patient_id': str(patient_id),
                                    'instance_number': str(instance_number)
                                })
                            except Exception as e:
                                continue

    def __len__(self):
        return len(self.dicom_files)

    def get_processed_data(self, idx):
        dicom_path = self.dicom_files[idx]
        start_time = time.time()

        try:
            dicom_data = pydicom.dcmread(dicom_path)
            image = dicom_data.pixel_array.astype(np.float32)
            processing_status = "Success"
        except Exception as e:
            image = np.zeros((512, 512), dtype=np.float32)
            processing_status = f"Failure: {str(e)}"

        if np.max(image) > np.min(image):
            image = (image - np.min(image)) / (np.max(image) - np.min(image))
        else:
            image = np.zeros_like(image)

        if image.shape != (512, 512):
            image_tensor = torch.tensor(image).unsqueeze(0)
            image_resized = F_resize.resize(image_tensor, (512, 512))
            image = image_resized.squeeze(0).numpy()

        image = torch.tensor(image).unsqueeze(0).unsqueeze(0)  # Добавляем batch dimension
        processing_time = time.time() - start_time

        return image, processing_status, processing_time, idx

    def get_dicom_info(self, idx):
        if idx < len(self.dicom_info):
            return self.dicom_info[idx]
        return {'path': 'N/A', 'study_uid': 'N/A', 'series_uid': 'N/A', 'patient_id': 'N/A', 'instance_number': 'N/A'}

    def cleanup(self):
        self.temp_dir.cleanup()

class OptimizedChestCTClassifier(nn.Module):
    def __init__(self):
        super(OptimizedChestCTClassifier, self).__init__()
        self.conv1 = nn.Conv2d(1, 32, 3, padding=1)
        self.bn1 = nn.BatchNorm2d(32)
        self.conv2 = nn.Conv2d(32, 64, 3, padding=1)
        self.bn2 = nn.BatchNorm2d(64)
        self.conv3 = nn.Conv2d(64, 128, 3, padding=1)
        self.bn3 = nn.BatchNorm2d(128)
        self.pool = nn.MaxPool2d(2, 2)
        self.dropout = nn.Dropout(0.3)

        self.fc_input_size = 128 * 64 * 64
        self.fc1 = nn.Linear(self.fc_input_size, 256)
        self.fc2 = nn.Linear(256, 1)

    def forward(self, x):
        x = self.pool(F.relu(self.bn1(self.conv1(x))))
        x = self.pool(F.relu(self.bn2(self.conv2(x))))
        x = self.pool(F.relu(self.bn3(self.conv3(x))))
        x = torch.flatten(x, 1)
        x = self.dropout(F.relu(self.fc1(x)))
        x = self.fc2(x)
        return x


def load_model(filepath, device):
    """Загрузка предобученной модели"""
    model = OptimizedChestCTClassifier()
    checkpoint = torch.load(filepath, map_location=device)

    # Если модель сохранена с архитектурой
    if 'model_state_dict' in checkpoint:
        model.load_state_dict(checkpoint['model_state_dict'])
    else:
        model.load_state_dict(checkpoint)

    model.to(device)
    model.eval()
    return model

# Глобальная переменная для хранения результата
if 'results_df' not in st.session_state:
    st.session_state.results_df = None
if 'processing_done' not in st.session_state:
    st.session_state.processing_done = False
if 'model_loaded' not in st.session_state:
    st.session_state.model_loaded = False


def main():
    st.markdown('<div class="main-header">ThoraX - Анализ КТ грудной клетки</div>', unsafe_allow_html=True)

    # Сайдбар
    with st.sidebar:
        st.header("Настройки")

        # Загрузка предобученной модели
        model_file = st.file_uploader(
            "Загрузите предобученную модель (.pth)",
            type=['pth'],
            accept_multiple_files=False,
            help="Файл модели может быть любого размера"
        )

        # Загрузка данных для обработки
        uploaded_file = st.file_uploader(
            "Загрузите ZIP архив с DICOM файлами",
            type=['zip'],
            accept_multiple_files=False,
            help="ZIP архив может содержать любую структуру папок"
        )

        use_gpu = st.checkbox("Использовать GPU", value=True)

        if st.button("Начать обработку", type="primary", use_container_width=True):
            if model_file is not None and uploaded_file is not None:
                # Сохраняем файлы во временные директории
                with tempfile.NamedTemporaryFile(delete=False, suffix='.pth') as model_tmp:
                    model_tmp.write(model_file.getvalue())
                    model_path = model_tmp.name

                with tempfile.NamedTemporaryFile(delete=False, suffix='.zip') as data_tmp:
                    data_tmp.write(uploaded_file.getvalue())
                    zip_path = data_tmp.name

                # Запускаем обработку
                process_data(model_path, zip_path, use_gpu)

                # Очищаем временные файлы
                if os.path.exists(model_path):
                    os.unlink(model_path)
                if os.path.exists(zip_path):
                    os.unlink(zip_path)
            else:
                st.error("Пожалуйста, загрузите как модель, так и архив с DICOM файлами")

    # Основная область
    col1, col2 = st.columns([2, 1])

    with col1:
        if st.session_state.processing_done and st.session_state.results_df is not None:
            # Отображение результатов
            display_results()
        else:
            # Стартовая страница
            st.markdown("""
            <div class="info-box">
            <h3>👋 Добро пожаловать!</h3>
            <p>Это приложение для автоматической классификации КТ снимков грудной клетки.</p>
            </div>
            """, unsafe_allow_html=True)

            st.header("Инструкция")
            st.markdown("""
            1. **Загрузите предобученную модель** (.pth файл)
            2. **Загрузите ZIP архив** с DICOM файлами (любая структура папок)
            3. **Нажмите "Начать обработку"** для запуска анализа
            4. **Скачайте результаты** после завершения
            """)

            st.header("Пример структуры ZIP архива")
            st.code("""
archive.zip
└── folder_name/
    ├── example1.dcm
    ├── example2.dcm
    ├── example3.dcm
    ├── example4.dcm
            """)

    with col2:
        st.header("🖥️ Информация о системе")

        # Информация о GPU
        if torch.cuda.is_available():
            gpu_name = torch.cuda.get_device_name(0)
            gpu_memory = torch.cuda.get_device_properties(0).total_memory / 1024 ** 3
            st.success("GPU доступен")
            st.write(f"**Устройство:** {gpu_name}")
            st.write(f"**Память:** {gpu_memory:.1f} GB")
        else:
            st.warning("GPU недоступен")
            st.write("Обработка будет на CPU")

        st.write(f"**PyTorch:** {torch.__version__}")
        st.write(f"**CUDA:** {torch.cuda.is_available()}")

        st.header("Выходные данные")
        st.markdown("""
        Файл **results.xlsx** будет содержать:
        - `path_to_study` - путь к файлу
        - `study_uid` - ID исследования
        - `series_uid` - ID серии
        - `patient_id` - ID пациента
        - `instance_number` - номер экземпляра
        - `probability_of_pathology` - вероятность (0.0-1.0)
        - `pathology` - класс (0=норма, 1=патология)
        - `processing_status` - статус обработки
        - `time_of_processing` - время (секунды)
        """)

def process_data(model_path, zip_path, use_gpu):
    """Обработка данных"""
    try:
        # Настройка устройства
        device = torch.device("cuda" if use_gpu and torch.cuda.is_available() else "cpu")

        # Загрузка модели
        with st.spinner("Загрузка модели..."):
            model = load_model(model_path, device)
            st.success("Модель загружена успешно!")

        # Загрузка данных
        with st.spinner("Загрузка данных..."):
            dataset = CTScanDataset(zip_path)
            if len(dataset) == 0:
                st.error("В архиве не найдено DICOM файлов! Проверьте содержимое архива.")
                st.session_state.processing_done = False
                return
            st.success(f"Найдено {len(dataset)} DICOM файлов")

        # Обработка данных
        st.header("Обработка данных")
        progress_bar = st.progress(0)
        status_text = st.empty()

        all_results = []
        with torch.no_grad():
            for i in range(len(dataset)):
                # Обновление прогресса
                progress = (i + 1) / len(dataset)
                progress_bar.progress(progress)
                status_text.text(f"Обработка файла {i + 1}/{len(dataset)}")

                # Получение данных
                image, processing_status, processing_time, idx = dataset.get_processed_data(i)

                # Перемещаем на устройство
                image = image.to(device)

                # Получаем предсказание
                with torch.amp.autocast('cuda'):
                    output = model(image)
                    probability = torch.sigmoid(output).cpu().numpy()[0][0]
                    prediction = int((probability > 0.5).astype(int))

                # Получаем информацию о DICOM файле
                dicom_info = dataset.get_dicom_info(idx)

                result = {
                    "path_to_study": dicom_info['path'],
                    "study_uid": dicom_info['study_uid'],
                    "series_uid": dicom_info['series_uid'],
                    "patient_id": dicom_info['patient_id'],
                    "instance_number": dicom_info['instance_number'],
                    "probability_of_pathology": float(probability),
                    "pathology": prediction,
                    "processing_status": processing_status,
                    "time_of_processing": float(processing_time)
                }
                all_results.append(result)

        # Создание DataFrame
        results_df = pd.DataFrame(all_results)

        # Сохранение результатов
        with st.spinner("Сохранение результатов..."):
            results_df.to_excel("results.xlsx", index=False)

        # Сохраняем результаты в session_state
        st.session_state.results_df = results_df
        st.session_state.processing_done = True

        # Очистка датасета
        dataset.cleanup()

    except Exception as e:
        st.error(f"Ошибка при обработке: {str(e)}")
        st.session_state.processing_done = False

def display_results():
    """Отображение результатов"""
    results_df = st.session_state.results_df

    st.header("Результаты обработки")

    # Проверка, есть ли данные для статистики
    if len(results_df) > 0:
        # Статистика результатов
        col1, col2, col3, col4 = st.columns(4)

        with col1:
            st.metric("Всего файлов", len(results_df))
        with col2:
            normal_cases = len(results_df[results_df['pathology'] == 0])
            st.metric("Нормальные", normal_cases)
        with col3:
            pathology_cases = len(results_df[results_df['pathology'] == 1])
            st.metric("Патологии", pathology_cases)
        with col4:
            success_cases = len(results_df[results_df['processing_status'] == 'Success'])
            st.metric("Успешно", success_cases)

        # Показать первые несколько результатов
        st.subheader("Первые результаты")
        st.dataframe(results_df.head(10))

        # Показать статистику по пациентам (если есть информация)
        if 'patient_id' in results_df.columns and 'patient_id' in results_df:
            unique_patients = results_df['patient_id'].nunique()
            if unique_patients > 1:
                st.subheader(f"Статистика по пациентам ({unique_patients} пациентов)")
                patient_stats = results_df.groupby('patient_id').agg({
                    'pathology': ['count', 'sum', 'mean'],
                    'probability_of_pathology': ['mean', 'max']
                }).round(3)
                st.dataframe(patient_stats.head())

        # Скачивание результатов
        st.subheader("Скачать результаты")
        col1, col2 = st.columns(2)

        with col1:
            excel_buffer = io.BytesIO()
            results_df.to_excel(excel_buffer, index=False)
            excel_buffer.seek(0)

            st.download_button(
                label="📊 Скачать Excel",
                data=excel_buffer,
                file_name="results.xlsx",
                mime="application/vnd.ms-excel"
            )

        with col2:
            high_prob = results_df[results_df['probability_of_pathology'] > 0.7]
            if len(high_prob) > 0:
                st.info(f"Найдено {len(high_prob)} случаев с высокой вероятностью патологии (>70%)")
                st.dataframe(high_prob[['path_to_study', 'probability_of_pathology']].head())
            else:
                st.success("Нет случаев с высокой вероятностью патологии")

    # Информация о результате
    st.markdown('<div class="success-box">', unsafe_allow_html=True)
    if len(results_df) > 0:
        st.success("Обработка завершена успешно!")
        st.write(f"**Созданные файлы:** results.xlsx")
        st.write(f"**Обработано файлов:** {len(results_df)}")
        st.write(f"**Среднее время на файл:** {results_df['time_of_processing'].mean():.3f} сек")
        st.write(f"**Точность модели:** Предсказания основаны на предобученной модели")
    else:
        st.warning("Обработка завершена, но не найдено ни одного DICOM файла.")
    st.markdown('</div>', unsafe_allow_html=True)

if __name__ == "__main__":
    main()