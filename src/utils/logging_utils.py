from datetime import datetime


def log(message: str):
    """Простой форматированный лог с таймстампом."""
    timestamp = datetime.now().strftime("%H:%M:%S")
    print(f"[{timestamp}] {message}")
