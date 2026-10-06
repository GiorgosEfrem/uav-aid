import sys
from pathlib import Path
import duckdb

# Add repository root to Python path.
REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT))

import pandas as pd
from scripts.utils import get_id_path_pairs_from
from scripts.xml_summary import read_xml_file


def sql_string(value):
    """Return a value that is safe to use as a DuckDB SQL string."""
    return str(value).replace("'", "''")


if __name__ == "__main__":
    DATASET_DIR = Path("Z://public_100_wings")

    NUM_OF_WINGS_TO_COMPILE = 400

    PUBLIC_IDs_FILE = f"data/public_{NUM_OF_WINGS_TO_COMPILE}_ids.csv"
    public_ids = pd.read_csv(PUBLIC_IDs_FILE)
    
    OUTPUT_PARQUET = DATASET_DIR / f"compiled_{NUM_OF_WINGS_TO_COMPILE}_mapped_field_data.parquet"

    id_path_pairs = get_id_path_pairs_from(DATASET_DIR)
    field_data_files = []

    for wing_id, wing_path in id_path_pairs:
        wing_path = Path(wing_path)
        xml_file = wing_path / f"wing_{wing_id}.xml"

        case_data = read_xml_file(xml_file, output_format="dataframe")
        simulated_aoas = case_data["Results"]["AoA"].tolist()
        
        for aoa in simulated_aoas:
            field_data_csv = wing_path / f"wing_{wing_id}_aoa_{aoa}_custom_mapped_field_data.csv"
            
            field_data_files.append(field_data_csv.resolve())

            print(f"Selected wing {wing_id}, AoA {aoa}.")

    if not field_data_files:
        raise FileNotFoundError("No field-data CSV files were selected.")

    input_files_sql = ",\n".join(f"'{sql_string(path.as_posix())}'" for path in field_data_files)

    # DuckDB reads only the CSV files selected from the XML summaries and
    # streams their required columns directly into the Parquet output.
    query = f"""
        COPY (
            SELECT
                Wing_ID,
                AoA,
                Node_ID,
                pressure AS p,
                "x-wall-shear" AS twx,
                "y-wall-shear" AS twy,
                "z-wall-shear" AS twz
            FROM read_csv(
                [{input_files_sql}],
                header = true,
                columns = {{
                    'Wing_ID': 'BIGINT',
                    'AoA': 'DOUBLE',
                    'Node_ID': 'BIGINT',
                    'pressure': 'DOUBLE',
                    'x-wall-shear': 'DOUBLE',
                    'y-wall-shear': 'DOUBLE',
                    'z-wall-shear': 'DOUBLE'
                }}
            )
        )
        TO '{sql_string(OUTPUT_PARQUET.resolve().as_posix())}'
        (
            FORMAT PARQUET,
            COMPRESSION ZSTD,
            ROW_GROUP_SIZE 100000
        );
    """

    if OUTPUT_PARQUET.exists():
        OUTPUT_PARQUET.unlink()

    with duckdb.connect() as connection:
        connection.execute(query)

    print(f"Exported {len(field_data_files)} field-data files to {OUTPUT_PARQUET}")