import os
import zipfile
import logging
import requests
from pathlib import Path

# Налаштування логування
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

class GeonamesIngestor:
    """
    Модуль для завантаження та розпакування даних GeoNames.
    """
    BASE_URL = "https://download.geonames.org/export/dump/"
    FILES_TO_DOWNLOAD = ["UA.zip", "alternateNames.zip"]
    
    def __init__(self, raw_dir: str = "../data/raw"):
        self.raw_dir = Path(raw_dir)
        self.raw_dir.mkdir(parents=True, exist_ok=True)
        
    def _download_file(self, filename: str) -> Path:
        url = f"{self.BASE_URL}{filename}"
        file_path = self.raw_dir / filename
        
        if file_path.exists():
            logger.info(f"Файл {filename} вже існує. Пропуск завантаження.")
            return file_path
            
        logger.info(f"Завантаження {url} -> {file_path}")
        response = requests.get(url, stream=True)
        response.raise_for_status()
        
        with open(file_path, "wb") as f:
            for chunk in response.iter_content(chunk_size=8192):
                f.write(chunk)
                
        logger.info(f"Завантаження {filename} завершено.")
        return file_path

    def _extract_zip(self, zip_path: Path):
        logger.info(f"Розпакування {zip_path.name}...")
        with zipfile.ZipFile(zip_path, 'r') as zip_ref:
            zip_ref.extractall(self.raw_dir)
        logger.info(f"Розпакування {zip_path.name} завершено.")

    def run_ingestion(self):
        """Головний метод запуску пайплайну ingestion."""
        for filename in self.FILES_TO_DOWNLOAD:
            zip_path = self._download_file(filename)
            self._extract_zip(zip_path)
        logger.info("Ingestion пайплайн успішно виконано.")

if __name__ == "__main__":
    # Для автономного запуску скрипта
    ingestor = GeonamesIngestor(raw_dir="data/raw")
    ingestor.run_ingestion()