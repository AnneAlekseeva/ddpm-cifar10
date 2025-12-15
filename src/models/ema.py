import torch

class EMA:
    """
    Экспоненциальное скользящее среднее весов модели.
    Используется для стабилизации обучения и лучшего сэмплинга.
    """
    def __init__(self, model, beta=0.9999):
        # коэффициент сглаживания (чем ближе к 1, тем медленнее обновления)
        self.beta = beta
        # ссылка на основную модель
        self.model = model
        # shadow - сглаженные веса
        self.shadow = {}
        # backup - временное хранение весов, когда переключаемся на EMA
        self.backup = {}

        # копируем начальные веса модели в shadow-веса
        # это начальная "усреднённая" модель
        for name, param in model.named_parameters():
            if param.requires_grad:
                # сохраняем копию данных (self.shadow не связан с реальной моделью)
                self.shadow[name] = param.data.clone()

    def update(self):
        """
        Обновление EMA-весов.
        Вызывается после каждого шага оптимизатора.
        Формула:
        EMA = beta * EMA_old + (1 - beta) * weight_current
        """
        for name, param in self.model.named_parameters():
            if param.requires_grad:
                # новое EMA-значение = сглаженное старое + маленькая часть новых весов
                new_average = self.beta * self.shadow[name] + (1.0 - self.beta) * param.data
                # сохраняем обновлённые EMA-веса
                self.shadow[name] = new_average.clone()

    def apply_shadow(self):
        """
        Подменяет текущие веса модели на EMA-веса.
        Используется при валидации или при генерации изображений.
        """
        for name, param in self.model.named_parameters():
            if param.requires_grad:
                # сохраним текущие веса в backup, чтобы вернуть их позже
                self.backup[name] = param.data.clone()
                # заменяем реальные веса начальными EMA-весами
                param.data = self.shadow[name]

    def restore(self):
        """
        Восстанавливает оригинальные веса модели
        (после того, как мы временно подменяли их EMA-весами).
        """
        for name, param in self.model.named_parameters():
            if param.requires_grad:
                param.data = self.backup[name]
        # очищаем backup
        self.backup = {}
