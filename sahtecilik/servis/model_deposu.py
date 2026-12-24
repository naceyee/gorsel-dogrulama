"""Ağır modellerin bir kez yüklenip paylaşılmasını sağlayan Singleton depo."""

from threading import RLock


class ModelDeposu:
    _ornek = None
    _kilit = RLock()

    def __new__(cls):
        with cls._kilit:
            if cls._ornek is None:
                cls._ornek = super().__new__(cls)
                cls._ornek._modeller = {}
        return cls._ornek

    def getir(self, anahtar: str, olusturucu):
        """Model daha önce yüklenmediyse olusturucu() ile yükler."""
        with self._kilit:
            if anahtar not in self._modeller:
                self._modeller[anahtar] = olusturucu()
            return self._modeller[anahtar]
