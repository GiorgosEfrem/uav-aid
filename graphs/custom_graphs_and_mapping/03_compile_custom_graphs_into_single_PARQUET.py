import sys
from pathlib import Path
import duckdb

# Add repository root to Python path.
REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT))

import pandas as pd
from scripts.utils import get_id_path_pairs_from


def sql_path(path):
    """Return a path that is safe to insert into a DuckDB SQL string."""
    return Path(path).as_posix().replace("'", "''")




if __name__ == "__main__":
    DATASET_DIR = Path("INSERT PATH TO public_500_wings")
    
    NUM_OF_WINGS_TO_COMPILE = 500
    PUBLIC_IDs_FILE = f"data/public_{NUM_OF_WINGS_TO_COMPILE}_ids.csv"
    public_ids = pd.read_csv(PUBLIC_IDs_FILE)
    
    OUTPUT_PARQUET = DATASET_DIR / f"compiled_{NUM_OF_WINGS_TO_COMPILE}_patch_graphs.parquet"
    
    id_path_pairs = get_id_path_pairs_from(DATASET_DIR)
    
    # Filter the id_path_pairs to include only wings listed in the public IDs file.
    id_path_pairs = [(wing_id, wing_path) for wing_id, wing_path in id_path_pairs if wing_id in public_ids["Wing_ID"].tolist()]
    print(f"Found {len(id_path_pairs)} wings in the public IDs list.")
    
    input_files = []

    for wing_id, wing_path in id_path_pairs:
        graph_csv = Path(wing_path) / f"custom_graph_{wing_id}.csv"

        if graph_csv.is_file():
            input_files.append(graph_csv)
            print(f"Found graph CSV for wing {wing_id}.")
        else:
            print(f"Warning: Expected CSV at {graph_csv} was not found.")

    if not input_files:
        raise FileNotFoundError("No wing graph CSV files were found.")

    input_paths_sql = ", ".join(f"'{sql_path(path)}'" for path in input_files)
    
    # COPY streams the CSV data through DuckDB directly into a compressed
    # Parquet file, avoiding a full combined DataFrame in Python memory.
    query = f"""
        COPY (
            SELECT
                Wing_ID,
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
                [{input_paths_sql}],
                header = true,
                columns = {{
                    'Wing_ID': 'BIGINT',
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

    print(f"Exported {len(input_files)} wing custom graph files to {OUTPUT_PARQUET}")