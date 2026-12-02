# Real Dataset EDA Project

A Streamlit dashboard for exploratory analysis of a Mall Customers-style dataset.

## Features
- Dark purple dashboard inspired by the supplied reference image
- Dataset overview, preview, data types and descriptive statistics
- Data quality checks and cleaning workflow
- Univariate, bivariate and multivariate analysis
- Interactive charts and correlation heatmap
- K-Means customer segmentation (default k=5)
- CSV upload, cleaned-data download and segmented-data download

## Requirements
Python 3.10 or newer is recommended.

## Run on Windows
1. Extract the ZIP file.
2. Open the extracted `real_dataset_eda_project` folder in VS Code.
3. Open Terminal > New Terminal.
4. Create a virtual environment:
   `python -m venv venv`
5. Activate it:
   `venv\\Scripts\\activate`
6. Install packages:
   `pip install -r requirements.txt`
7. Start the dashboard:
   `streamlit run app.py`
8. Open the local URL shown in the terminal (usually http://localhost:8501).

## Dataset
`data/Mall_Customers.csv` contains 200 sample customer records and five columns:
CustomerID, Gender, Age, Annual Income (k$), Spending Score (1-100).

This is a Mall Customers-style sample dataset created for this project. If you have a separately sourced official dataset, replace the CSV while preserving the column names, or upload a compatible CSV in the sidebar.

## Deploy publicly
The easiest option is Streamlit Community Cloud:
1. Create a GitHub repository.
2. Upload the project files and folders (do not upload your `venv` folder).
3. Visit https://share.streamlit.io/ and sign in with GitHub.
4. Select your repository, branch, and `app.py`.
5. Deploy. Streamlit will provide a public URL.

## Notes
- K-Means is an unsupervised learning algorithm used here for exploratory segmentation.
- Cluster labels are arbitrary identifiers.
- Correlation does not imply causation.
