import sys
from pathlib import Path
from tempfile import TemporaryDirectory
from uuid import uuid4
import duckdb

# Add repository root to Python path.
REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT))

import numpy as np
import pandas as pd
from scripts.utils import get_id_path_pairs_from


def sql_string(value):
    """Return a value that is safe to use as a DuckDB SQL string."""
    return str(value).replace("'", "''")


def read_mapped_fields(path, wing_id):
    """Flatten one wing's mapped targets and restore the original units."""
    with np.load(path, allow_pickle=False) as mapped:
        aoas = mapped["aoa_deg"]
        targets = mapped["targets"]
        field_names = mapped["field_names"].tolist()
        q = mapped["q_pa"].item()
        pressure_reference = mapped["pressure_reference_pa"].item()

    num_aoas, num_nodes, _ = targets.shape
    cp, cf_x, cf_y, cf_z = (
        targets[:, :, field_names.index(name)].ravel()
        for name in ("Cp", "Cf_x", "Cf_y", "Cf_z")
    )

    return pd.DataFrame({
        "Wing_ID": np.full(num_aoas * num_nodes, wing_id, dtype=np.int64),
        "AoA": np.repeat(aoas, num_nodes),
        # Patch index is the Node_ID written to the corresponding graph CSV.
        "Node_ID": np.tile(np.arange(num_nodes, dtype=np.int64), num_aoas),
        "p": cp * q + pressure_reference,
        "twx": cf_x * q,
        "twy": cf_y * q,
        "twz": cf_z * q,
    })


if __name__ == "__main__":
    DATASET_DIR = Path("INSERT PATH TO public_500_wings")

    NUM_OF_WINGS_TO_COMPILE = 500
    
    PUBLIC_IDs_FILE = f"data/public_{NUM_OF_WINGS_TO_COMPILE}_ids.csv"
    public_ids = pd.read_csv(PUBLIC_IDs_FILE)

    OUTPUT_PARQUET = DATASET_DIR / f"compiled_{NUM_OF_WINGS_TO_COMPILE}_mapped_patch_field_data.parquet"
    
    id_path_pairs = get_id_path_pairs_from(DATASET_DIR)

    # Filter the id_path_pairs to include only wings listed in the public IDs file.
    id_path_pairs = [(wing_id, wing_path) for wing_id, wing_path in id_path_pairs if wing_id in public_ids["Wing_ID"].tolist()]
    print(f"Found {len(id_path_pairs)} wings in the public IDs list.")
    

    mapped_files = [
        (wing_id, Path(wing_path) / f"custom_graph_{wing_id}_maps.npz")
        for wing_id, wing_path in id_path_pairs
    ]

    if not mapped_files:
        raise FileNotFoundError("No mapped-field NPZ files were selected.")

    # Stage one wing at a time in DuckDB on disk, then write a single Parquet.
    TEMP_PARQUET = OUTPUT_PARQUET.with_name(f"{OUTPUT_PARQUET.stem}.{uuid4().hex}.tmp.parquet")

    try:
        with TemporaryDirectory() as temp_dir:
            with duckdb.connect(str(Path(temp_dir) / "mapped_fields.duckdb")) as connection:
                connection.execute("""
                    CREATE TABLE mapped_fields (
                        Wing_ID BIGINT,
                        AoA DOUBLE,
                        Node_ID BIGINT,
                        p DOUBLE,
                        twx DOUBLE,
                        twy DOUBLE,
                        twz DOUBLE
                    );
                """)

                for wing_id, mapped_file in mapped_files:
                    wing_fields = read_mapped_fields(mapped_file, wing_id)
                    connection.append("mapped_fields", wing_fields)
                    print(f"Selected wing {wing_id}, {len(wing_fields):,} mapped rows.")

                connection.execute(f"""
                    COPY mapped_fields
                    TO '{sql_string(TEMP_PARQUET.resolve().as_posix())}'
                    (
                        FORMAT PARQUET,
                        COMPRESSION ZSTD,
                        ROW_GROUP_SIZE 100000
                    );
                """)

        TEMP_PARQUET.replace(OUTPUT_PARQUET)

    finally:
        TEMP_PARQUET.unlink(missing_ok=True)

    print(f"Exported {len(mapped_files)} wing NPZ files to {OUTPUT_PARQUET}")
