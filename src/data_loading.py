import pandas as pd
import numpy as np
import urllib.request
import zipfile
import os


def download_wine_data():
    """Download and extract wine quality dataset"""
    url = "https://archive.ics.uci.edu/static/public/186/wine+quality.zip"

    # Create directories
    os.makedirs("data/raw", exist_ok=True)

    zip_filename = "data/raw/wine_quality.zip"
    extract_dir = "data/raw"

    # Download the file
    print("Downloading wine quality dataset...")
    urllib.request.urlretrieve(url, zip_filename)

    # Extract the zip file
    print("Extracting files...")
    with zipfile.ZipFile(zip_filename, "r") as zip_ref:
        zip_ref.extractall(extract_dir)

    # Clean up zip file
    os.remove(zip_filename)
    print("Dataset downloaded and extracted successfully!")


def load_wine_data():
    """Load and combine red and white wine datasets"""
    # Check if data exists, if not download it
    if not os.path.exists("data/raw/winequality-red.csv"):
        download_wine_data()

    # Load datasets
    print("Loading wine datasets...")
    red_df = pd.read_csv("data/raw/winequality-red.csv", sep=";")
    white_df = pd.read_csv("data/raw/winequality-white.csv", sep=";")

    # Add wine type column
    red_df["wine_type"] = "red"
    white_df["wine_type"] = "white"

    # Combine datasets
    df = pd.concat([red_df, white_df], ignore_index=True)

    print("Dataset loaded successfully!")
    print(f"Total samples: {df.shape[0]}")
    print(f"Red wines: {len(red_df)}")
    print(f"White wines: {len(white_df)}")
    print(f"Features: {df.shape[1]}")

    return df


def get_data_info(df):
    """Display basic information about the dataset"""
    print("\n" + "=" * 50)
    print("DATASET INFORMATION")
    print("=" * 50)

    print("Shape: {df.shape}")
    print("\nData types:")
    print(df.dtypes)

    print("\nNull values:")
    print(df.isnull().sum())

    print("\nQuality distribution:")
    print(df["quality"].value_counts().sort_index())

    print("\nWine type distribution:")
    print(df["wine_type"].value_counts())

    print("\nBasic statistics:")
    print(df.describe())
