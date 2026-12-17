
from flask import Flask, render_template, request
import pandas as pd
import numpy as np
import joblib
from pathlib import Path
from werkzeug.utils import secure_filename

app = Flask(__name__)

# Maximum upload size: 50 MB
app.config["MAX_CONTENT_LENGTH"] = 50 * 1024 * 1024

# Load the trained model package
model_package = joblib.load("model.pkl")

model = model_package["model"]
expected_features = model_package["features"]

print("Random Forest model loaded successfully!")
print("Expected features:", len(expected_features))


@app.route("/", methods=["GET", "POST"])
def home():
    result = None
    total_rows = 0
    ransomware_count = 0
    benign_count = 0
    error = None

    if request.method == "POST":

        # Check whether a file was uploaded
        if "file" not in request.files:
            error = "Please select a CSV file."

        else:
            file = request.files["file"]

            if file.filename == "":
                error = "Please select a CSV file."

            elif Path(secure_filename(file.filename)).suffix.lower() != ".csv":
                error = "Please upload a CSV file only."

            else:
                try:
                    # Read uploaded CSV
                    data = pd.read_csv(file)

                    if data.empty:
                        raise ValueError("The uploaded CSV file is empty.")

                    # Clean column names
                    data.columns = data.columns.str.strip()

                    # Remove duplicate column names
                    data = data.loc[
                        :, ~data.columns.duplicated()
                    ]

                    # Remove non-feature columns if present
                    columns_to_remove = [
                        "Flow ID",
                        "Source IP",
                        "Destination IP",
                        "Timestamp",
                        "Label"
                    ]

                    data.drop(
                        columns=[
                            column for column in columns_to_remove
                            if column in data.columns
                        ],
                        inplace=True
                    )

                    # Check that all expected features are present
                    missing_features = [
                        feature for feature in expected_features
                        if feature not in data.columns
                    ]

                    if missing_features:
                        error = (
                            "The uploaded CSV is missing "
                            f"{len(missing_features)} required features. "
                            "Please use a compatible CICAndMal2017 "
                            "network-flow CSV file."
                        )

                    else:
                        # Use exactly the features and order
                        # expected by the trained model
                        X = data[expected_features].copy()

                        # Convert feature values to numeric
                        X = X.apply(
                            pd.to_numeric,
                            errors="coerce"
                        )

                        # Replace invalid infinite values
                        X.replace(
                            [np.inf, -np.inf],
                            np.nan,
                            inplace=True
                        )

                        # Remove rows with invalid feature values
                        valid_rows = X.notna().all(axis=1)
                        X = X.loc[valid_rows]

                        if X.empty:
                            error = (
                                "No valid network-flow records "
                                "were found in the uploaded file."
                            )

                        else:
                            # Predict each network flow
                            predictions = model.predict(X)

                            total_rows = len(predictions)
                            ransomware_count = int(
                                (predictions == 1).sum()
                            )
                            benign_count = int(
                                (predictions == 0).sum()
                            )

                            # Calculate percentages
                            ransomware_percentage = (
                                ransomware_count / total_rows
                            ) * 100

                            benign_percentage = (
                                benign_count / total_rows
                            ) * 100

                            # Overall file-level message
                            if ransomware_count > 0:
                                result = (
                                    "RANSOMWARE-LIKE ACTIVITY DETECTED"
                                )
                            else:
                                result = (
                                    "NO RANSOMWARE-LIKE FLOWS DETECTED"
                                )

                            print("\nAnalysis completed")
                            print("Valid flows:", total_rows)
                            print(
                                "Ransomware-like flows:",
                                ransomware_count
                            )
                            print(
                                "Benign-predicted flows:",
                                benign_count
                            )

                except pd.errors.EmptyDataError:
                    error = "The uploaded CSV file contains no data."

                except pd.errors.ParserError:
                    error = (
                        "Unable to read this CSV file. "
                        "Please check its format."
                    )

                except Exception as e:
                    app.logger.exception("CSV processing failed")
                    error = (
                        "Unable to process this file. "
                        f"Details: {str(e)}"
                    )

    return render_template(
        "index.html",
        result=result,
        total_rows=total_rows,
        ransomware_count=ransomware_count,
        benign_count=benign_count,
        error=error
    )


@app.errorhandler(413)
def file_too_large(error):
    return (
        "File too large. Please upload a CSV smaller than 50 MB.",
        413
    )


if __name__ == "__main__":
    app.run(debug=True)
