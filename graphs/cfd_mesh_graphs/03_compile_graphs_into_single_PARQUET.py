import sys
from pathlib import Path
import duckdb

# Add repository root to Python path.
REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT))

from scripts.utils import get_id_path_pairs_from


def sql_path(path):
    """Return a path that is safe to insert into a DuckDB SQL string."""
    return Path(path).as_posix().replace("'", "''")




if __name__ == "__main__":
    DATASET_DIR = Path("INSERT PATH TO public_500_wings")
    OUTPUT_PARQUET = DATASET_DIR / "compiled_500_graphs.parquet"

    id_path_pairs = get_id_path_pairs_from(DATASET_DIR)
    number_of_input_files = 0

    for wing_id, wing_path in id_path_pairs:
        graph_csv = Path(wing_path) / f"wing_{wing_id}_cfd_mesh_surface_graph.csv"

        if graph_csv.exists():
            number_of_input_files += 1
            print(f"Found graph CSV for wing {wing_id}.")
        else:
            print(f"Warning: Expected CSV at {graph_csv} was not found.")

    if number_of_input_files == 0:
        raise FileNotFoundError("No wing graph CSV files were found.")

    input_glob = DATASET_DIR / "wing_*" / "wing_*_cfd_mesh_surface_graph.csv"
    
    # COPY streams the CSV data through DuckDB directly into a compressed
    # Parquet file, avoiding a full combined DataFrame in Python memory.
    query = f"""
        COPY (
            SELECT
                CAST(
                    regexp_extract(filename, 'wing_([0-9]+)', 1)
                    AS BIGINT
                ) AS Wing_ID,
                Node_ID,
                x,
                y,
                z,
                nx,
                ny,
                nz,
                area,
                Connected_Node_IDs
            FROM read_csv(
                '{sql_path(input_glob)}',
                header = true,
                filename = true,
                columns = {{
                    'Node_ID': 'BIGINT',
                    'x': 'DOUBLE',
                    'y': 'DOUBLE',
                    'z': 'DOUBLE',
                    'nx': 'DOUBLE',
                    'ny': 'DOUBLE',
                    'nz': 'DOUBLE',
                    'area': 'DOUBLE',
                    'Connected_Node_IDs': 'VARCHAR'
                }}
            )
        )
        TO '{sql_path(OUTPUT_PARQUET)}'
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

    print(f"Exported {number_of_input_files} wing graph files to {OUTPUT_PARQUET}")