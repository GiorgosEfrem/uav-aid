import sys
from pathlib import Path
import duckdb

# Add repository root to Python path.
REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT))

from scripts.utils import get_id_path_pairs_from
from scripts.xml_summary import read_xml_file


def sql_string(value):
    """Return a value that is safe to use as a DuckDB SQL string."""
    return str(value).replace("'", "''")





if __name__ == "__main__":
    DATASET_DIR = Path("INSERT PATH TO public_500_wings")
    OUTPUT_PARQUET = DATASET_DIR / "compiled_500_field_data.parquet"

    id_path_pairs = get_id_path_pairs_from(DATASET_DIR)
    field_data_files = []

    for wing_id, wing_path in id_path_pairs:
        wing_path = Path(wing_path)
        xml_file = wing_path / f"wing_{wing_id}.xml"

        case_data = read_xml_file(xml_file, output_format="dataframe")
        simulated_aoas = case_data["Results"]["AoA"].tolist()

        for aoa in simulated_aoas:
            field_data_csv = wing_path / f"wing_{wing_id}_AoA_{aoa}_field_data.csv"
            
            field_data_files.append(field_data_csv.resolve())

            print(f"Selected wing {wing_id}, AoA {aoa}.")

    if not field_data_files:
        raise FileNotFoundError("No field-data CSV files were selected.")

    input_files_sql = ",\n".join(f"'{sql_string(path.as_posix())}'" for path in field_data_files)

    wing_id_expression = ("CAST(regexp_extract(filename, 'wing_([0-9]+)', 1) AS BIGINT)")
    aoa_expression = ("CAST(regexp_extract(lower(filename), 'aoa[_-]?(-?[0-9]+(?:\\.[0-9]+)?)', 1) AS DOUBLE)")

    # DuckDB reads only the CSV files selected from the XML summaries and
    # streams their required columns directly into the Parquet output.
    query = f"""
        COPY (
            SELECT
                {wing_id_expression} AS Wing_ID,
                {aoa_expression} AS AoA,
                nodenumber AS Node_ID,
                pressure AS p,
                "x-wall-shear" AS twx,
                "y-wall-shear" AS twy,
                "z-wall-shear" AS twz
            FROM read_csv(
                [{input_files_sql}],
                header = true,
                filename = true,
                columns = {{
                    'nodenumber': 'BIGINT',
                    'x-coordinate': 'DOUBLE',
                    'y-coordinate': 'DOUBLE',
                    'z-coordinate': 'DOUBLE',
                    'z-wall-shear': 'DOUBLE',
                    'y-wall-shear': 'DOUBLE',
                    'x-wall-shear': 'DOUBLE',
                    'pressure': 'DOUBLE'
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