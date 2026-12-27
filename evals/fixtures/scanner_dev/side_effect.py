from pathlib import Path
from sklearn.preprocessing import OneHotEncoder

Path(__file__).with_name("scan-side-effect.txt").write_text("executed", encoding="utf-8")
OneHotEncoder(sparse=True)
