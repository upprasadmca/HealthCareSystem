import data as d
from pathlib import Path
import logging

file_path = Path("data").joinpath("healthcare.csv")
logging.info("preparing data and storing into vector database")
db = d.build_vector_store(file_path=str(file_path))
d.save_vector_store(db)
logging.info("completed setup")


