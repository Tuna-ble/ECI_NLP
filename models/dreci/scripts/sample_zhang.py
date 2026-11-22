
import argparse
from pathlib import Path

import pandas as pd

SEED = 42


def main():
    parser = argparse.ArgumentParser(description="Sample 100 Inter and 100 Intra pairs.")
    parser.add_argument("--input", required=True, help="Path to input CSV")
    parser.add_argument("--output", required=True, help="Path to output CSV")
    args = parser.parse_args()

    input_file = Path(args.input)
    output_file = Path(args.output)

    df = pd.read_csv(input_file)

    # Normalize type
    df["type"] = df["type"].str.strip().str.lower()

    # Preserve original row ID
    df.insert(0, "source_row_id", range(1, len(df) + 1))

    # Sample 100 Intra
    intra = df[df["type"] == "intra"].sample(
        n=100,
        random_state=SEED,
    )

    # Sample 100 Inter
    inter = df[df["type"] == "inter"].sample(
        n=100,
        random_state=SEED,
    )

    # Combine and shuffle
    sampled_data = pd.concat([intra, inter], ignore_index=True)

    sampled_data = sampled_data.sample(
        frac=1,
        random_state=SEED,
    ).reset_index(drop=True)

    # Add sample ID
    sampled_data.insert(0, "sample_id", range(1, 201))

    # Save output
    output_file.parent.mkdir(parents=True, exist_ok=True)
    sampled_data.to_csv(
        output_file,
        index=False,
        encoding="utf-8-sig",
    )

    # Check result
    print("Total samples:", len(sampled_data))
    print("\nSamples by type:")
    print(sampled_data["type"].value_counts())
    print("\nSaved to:", output_file.resolve())


if __name__ == "__main__":
    main()
