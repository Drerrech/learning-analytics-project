"""Loading the OULAD CSV tables."""

from pathlib import Path

import pandas as pd

DATA_DIR = Path(__file__).resolve().parent.parent / "data"

KEY = ["code_module", "code_presentation", "id_student"]
PRESENTATION = ["code_module", "code_presentation"]


def load_tables(data_dir: Path | str = DATA_DIR) -> dict[str, pd.DataFrame]:
    """Read the seven OULAD tables into a dict keyed by table name."""
    data_dir = Path(data_dir)
    if not (data_dir / "studentInfo.csv").exists():
        raise FileNotFoundError(
            f"OULAD not found in {data_dir}. Run `python download_data.py` first."
        )
    read = lambda name, **kw: pd.read_csv(data_dir / f"{name}.csv", **kw)  # noqa: E731
    return {
        "courses": read("courses"),
        "assessments": read("assessments"),
        "student_assessment": read("studentAssessment"),
        "student_info": read("studentInfo"),
        "student_registration": read("studentRegistration"),
        "vle": read("vle", usecols=["id_site", "activity_type"]),
        "student_vle": read(
            "studentVle",
            dtype={"id_student": "int32", "id_site": "int32",
                   "date": "int16", "sum_click": "int32"},
        ),
    }
