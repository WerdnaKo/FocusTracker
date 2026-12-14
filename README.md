# 🎯 FocusTracker — Real-Time Attention & Fatigue Monitoring System

Клиент-серверное десктопное приложение на **Python** с компьютерным зрением для мониторинга концентрации внимания и усталости в реальном времени (EdTech / HR-Tech).

## Возможности

- **Компьютерное зрение (OpenCV + MediaPipe FaceMesh):**
  - Детекция усталости глаз по метрике **EAR (Eye Aspect Ratio)** с индивидуальной автокалибровкой (`focus_analyzer.py`).
  - Оценка 3D-положения головы (**Head Pose Estimation**: Pitch / Yaw) со сглаживанием и определением направления взгляда.
- **Клиент-серверная архитектура (TCP Sockets + Multithreading):**
  - `server_teacher.py` — панель преподавателя (*EdTech Focus Server*) на **CustomTkinter**: отображает живые карточки подключённых учеников и их текущий статус концентрации.
  - `client_student.py` — клиент ученика с видеопотоком веб-камеры, анализом внимания и передачей статусов на сервер по JSON/TCP.
- **Автономный режим и аналитика сессий:**
  - `main_gui.py` — локальное GUI-приложение с тёмной темой.
  - `session_logger.py` — покадровое логирование статусов и экспорт отчёта по сессии в CSV.

## Структура проекта

```text
FocusTracker/
├── focus_analyzer.py   # CV-анализатор: EAR (усталость глаз) + 3D Head Pose + калибровка
├── server_teacher.py   # TCP-сервер и GUI-дашборд преподавателя (CustomTkinter)
├── client_student.py   # Клиент ученика (OpenCV + MediaPipe + TCP-клиент)
├── main_gui.py         # Автономное десктопное приложение
├── main.py             # Консольный MVP-режим OpenCV
├── session_logger.py   # Логгер и генератор отчётов сессии (CSV)
└── requirements.txt    # Зависимости проекта
```

## Установка и запуск

```bash
pip install -r requirements.txt

# Автономный GUI-режим
python main_gui.py

# Или клиент-серверный режим (в двух терминалах):
python server_teacher.py
python client_student.py
```

## Стек

`Python` · `OpenCV` · `MediaPipe` · `NumPy` · `CustomTkinter` · `TCP Sockets` · `Multithreading`
