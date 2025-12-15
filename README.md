# DDPM-CIFAR10 | Курсовая работа по нейронным сетям

**Тема:** *Генерация изображений при помощи диффузионной вероятностной модели (DDPM)*  

**Авторы:** Баранова Анна Алексеевна, Осипенко Алексей Игоревич, Кудряшов Александр Юрьевич

**Среда разработки:** Python 3.9.10, PyTorch 2.x, VSCode

**Датасет:** [CIFAR-10](https://www.cs.toronto.edu/~kriz/cifar.html)

---

## Краткое описание проекта

Цель проекта - реализовать с нуля диффузионную вероятностную модель (DDPM) для генерации изображений на датасете **CIFAR-10**, поэтапно воспроизводя ключевые этапы:  
1. Прямой процесс добавления шума *(forward diffusion)*  
2. Обратный процесс восстановления изображения *(reverse sampling)*  
3. Архитектуру **U-Net** для предсказания шума  
4. Визуализацию и анализ процесса обучения  

Проект выполняется в рамках курсовой работы по дисциплине *«Нейронные сети»*.

---

## Установка и запуск

### 1. Клонировать репозиторий
```bash
git clone https://github.com/AnneAlekseeva/ddpm-cifar10.git
cd ddpm-cifar10
```
### 2. Создать виртуальное окружение
```bash
python -m venv venv
```

### 3. Активировать окружение

Windows PowerShell
```bash
venv\Scripts\Activate
```

Linux / macOS
```bash
source venv/bin/activate
```

### 4. Установить зависимости
```bash
pip install -r requirements.txt --index-url https://download.pytorch.org/whl/cu121
```

### 5. Проверить установку и загрузку данных
```bash
python src/main.py
```

### 6. Запустить обучение
```bash
python -m src.training.train
```

### 7. Посмотреть графики обучения модели
```bash
tensorboard --logdir experiments/logs --port 6006
```

### 8. Запустить интерфейс на gradio
```bash
python -m src.ui.app_gradio
```
---






 
