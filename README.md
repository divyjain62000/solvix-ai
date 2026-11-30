# SolvixAI – Data Intelligence Platform

<p align="center">
  <strong>From Raw Data to Clean, Analysis-Ready Data</strong>
</p>

SolvixAI is a data intelligence platform designed to simplify dataset exploration, data quality assessment, statistical analysis, and data cleaning through a unified workspace.

It helps users understand their datasets, identify data quality issues, handle missing values, detect and treat outliers, manage dataset versions, and export cleaned data.

Built with Python, Streamlit, Pandas, and MongoDB, SolvixAI brings essential data preparation workflows together in one application.

---

## 🚀 Key Features

### 1. Dataset Ingestion
- Upload CSV datasets.
- Process datasets using supported processing modes.
- Maintain dataset metadata.
- Establish a structured dataset workflow.

### 2. Dashboard
- Centralized application workspace.
- Easy navigation across platform modules.
- Current dataset information.

### 3. Dataset Overview
- Explore dataset dimensions.
- Inspect column information.
- View inferred data types.
- Understand numerical and categorical characteristics.
- Access dataset profiling information.

### 4. Data Quality Assessment
- Identify missing values.
- Analyze missing-value distribution across columns.
- Inspect data quality indicators.
- Identify areas requiring data preparation.

### 5. Statistical Analysis
- Generate descriptive statistical summaries.
- Explore numerical characteristics.
- Understand distributions and statistical patterns.

### 6. Relationship Analysis
- Explore relationships between dataset variables.
- Visualize potential correlations and patterns.
- Investigate relationships between numerical and categorical attributes.

### 7. Data Cleaning

SolvixAI provides a dedicated workspace for preparing datasets.

**Missing Value Treatment**
- Mean imputation.
- Median imputation.
- Other supported missing-value handling strategies.

**Outlier Detection**
- Interquartile Range (IQR) method.
- Identify potential extreme observations.
- Analyze outliers in numerical columns.

**Outlier Treatment**
- IQR-based capping.
- Outlier removal.
- Before-and-after cleaning preview.

### 8. Dataset Versioning
- Create new dataset versions after cleaning.
- Maintain version history.
- Track relationships between parent and child versions.
- Preserve the original uploaded dataset.
- Associate profiles with dataset versions.

### 9. Dataset Export
- Select a dataset version for export.
- Export processed datasets as CSV.
- Support in-memory and chunked dataset loading approaches.
- Download the cleaned dataset for further use.

---

## 🛠️ Technology Stack

| Technology | Purpose |
|---|---|
| Python | Core programming language |
| Streamlit | Interactive user interface |
| Pandas | Data manipulation and analysis |
| NumPy | Numerical operations |
| MongoDB | Dataset metadata, profiles, and version metadata |
| PyArrow | Parquet dataset storage |
| Pytest | Available testing framework |

---

## 🏗️ Project Architecture

SolvixAI follows a layered architecture to separate application workflows, business logic, and infrastructure responsibilities.

```text
SolvixAI/
│
├── backend/
│   ├── application/
│   │   ├── Dataset workflows
│   │   ├── Profiling workflows
│   │   ├── Cleaning workflows
│   │   ├── Versioning workflows
│   │   └── Export workflows
│   │
│   ├── core/
│   │   ├── ingestion/
│   │   ├── profiling/
│   │   ├── cleaning/
│   │   └── versioning/
│   │
│   └── infrastructure/
│       ├── database/
│       │   └── repositories/
│       └── storage/
│
├── frontend/
│   ├── components/
│   │   └── sidebar.py
│   │
│   ├── pages/
│   │   ├── upload.py
│   │   ├── overview.py
│   │   ├── quality.py
│   │   ├── statistical_analysis.py
│   │   ├── relationship_analysis.py
│   │   ├── data_cleaning.py
│   │   └── export_dataset.py
│   │
│   └── app.py
│
├── requirements.txt
├── README.md
└── .gitignore
```

*Note: This is a high-level representation of the project structure; additional modules and files may exist.*

### Architectural Flow

```text
        Streamlit Frontend
                |
                v
       Application Workflows
                |
                v
         Core Services
                |
                v
          Infrastructure
           /         \
          v           v
      MongoDB     File Storage
```

**Architecture principles:**
- Separation of concerns.
- Reusable core services.
- Application-level workflow orchestration.
- Repository-based data access.
- Separation of metadata storage and dataset file storage.

---

## 🔄 Typical Workflow

A typical SolvixAI workflow looks like this:

1. Upload a CSV dataset.
2. Explore the dataset overview and profile.
3. Assess data quality.
4. Perform statistical analysis.
5. Investigate relationships between variables.
6. Identify missing values and outliers.
7. Apply appropriate cleaning strategies.
8. Review before-and-after cleaning results.
9. Create a new dataset version.
10. Export the cleaned dataset.

---

## 📊 Demonstration Dataset

For demonstration purposes, SolvixAI uses the **Hotel Booking Demand dataset**.

The dataset contains hotel booking information and provides a practical example for exploring real-world data quality and cleaning challenges.

**Dataset:** Hotel Booking Demand

**Source:** [TidyTuesday – Hotel Bookings Dataset](https://github.com/rfordatascience/tidytuesday/blob/master/data/2020/2020-02-11/hotels.csv)

### Example Demonstration Scenarios

| Column | Demonstration |
|---|---|
| `agent` | Missing-value treatment using median |
| `adr` | Outlier detection using IQR |
| `adr` | Outlier treatment using IQR capping |
| `lead_time` | Numerical analysis and outlier exploration |
| `country` | Missing-value assessment |
| `is_canceled` | Statistical and relationship analysis |

---

## ⚙️ Installation and Setup

### Prerequisites

Make sure you have the following installed:

- Python 3.10 or later (subject to project dependency compatibility).
- MongoDB.
- Git.
- pip.

### 1. Clone the Repository

```bash
git clone https://github.com/YOUR_USERNAME/SolvixAI.git
```

Navigate into the project directory:

```bash
cd SolvixAI
```

### 2. Create a Virtual Environment

**Windows:**

```powershell
python -m venv venv
```

Activate it:

```powershell
.\venv\Scripts\Activate.ps1
```

**Linux/macOS:**

```bash
python3 -m venv venv
source venv/bin/activate
```

### 3. Install Dependencies

```bash
pip install -r requirements.txt
```

### 4. Configure MongoDB

Ensure MongoDB is running and configure its connection settings according to the project's database configuration in:

```text
backend/infrastructure/database/mongodb.py
```

### 5. Run the Application

From the project root:

```bash
streamlit run frontend/app.py
```

Open the local application in your browser:

```text
http://localhost:8501
```

---

## 🎯 Example: Data Cleaning Workflow

Consider a hotel booking dataset containing missing values and unusually high ADR values.

**Step 1 – Identify data quality issues**

Inspect the dataset and identify missing values in the `agent` column.

**Step 2 – Handle missing values**

Apply median imputation to fill missing values.

**Step 3 – Detect outliers**

Select the `adr` column and use the IQR method to identify potential outliers.

**Step 4 – Treat outliers**

Apply IQR-based capping to limit extreme values to the calculated boundaries.

**Step 5 – Review changes**

Use the before-and-after preview to inspect the cleaning results.

**Step 6 – Create a new version**

Save the cleaned dataset as a new version while retaining the original dataset.

**Step 7 – Export**

Select the latest cleaned version and download it as a CSV file.

---

## 🔐 Data Management

SolvixAI separates dataset file storage from dataset metadata management.

- MongoDB stores dataset metadata, profiles, and version information.
- Parquet is used for persisted dataset versions.
- The original uploaded dataset is preserved.
- Cleaning operations create new dataset versions.
- Export functionality allows users to retrieve the selected version.

---

## 🗺️ Project Roadmap

Potential areas for future development include:

- Advanced data quality rules.
- Additional data-cleaning strategies.
- More comprehensive profiling capabilities.
- Enhanced dataset comparison between versions.
- Automated data quality recommendations.
- AI-assisted data insights.
- FastAPI-based backend integration.
- User authentication and access management.
- Advanced reporting and visualization.

*These are potential future enhancements and are not claims of currently implemented functionality.*

---

## 🤝 Contributions

Suggestions, feedback, and contributions are welcome.

If you find an issue or have an idea for improvement, feel free to open an issue or submit a pull request.

---

## 👨‍💻 About

**SolvixAI** is a project focused on making data exploration, quality assessment, and preparation more structured and accessible.

The objective is to bring essential data workflows into one unified platform and provide a foundation for more advanced data intelligence capabilities.

---

<p align="center">
  <strong>SolvixAI – Making Data Preparation Smarter and Simpler.</strong>
</p>