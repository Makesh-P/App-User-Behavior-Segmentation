# App User Behavior Segmentation

An end-to-end data science project that groups 50,000 app users into behavioural segments using Python and K-Means clustering, then presents the results and customer actions in a Power BI dashboard.

## Overview

This project explores how users engage with a mobile and web app: sessions, usage time, crashes, support tickets, subscriptions, app versions, ratings, churn risk and marketing sources. Two clustering models are compared, the best one is trained, and each segment is mapped to a business action for marketing, product and retention teams.

## Dashboard Preview

![App User Behavior Segmentation Dashboard](screenshots/dashboard_overview.png)


## Features

- Clean and prepare data using Pandas and NumPy
- Select and scale behavioural features for clustering
- Compare K-Means and Agglomerative clustering with three label-free metrics
- Choose the number of clusters with the elbow method and cluster metrics
- Visualise clusters in 2D using PCA
- Profile each cluster and name it as a user segment
- Map each segment to a business action
- Visualise KPIs and segments in Power BI with a device-type filter

## Tech Stack

| Area | Tools |
|---|---|
| Programming | Python, DAX |
| Data analysis | Pandas, NumPy, Matplotlib |
| Machine learning | Scikit-learn (StandardScaler, K-Means, Agglomerative Clustering, PCA) |
| Dashboard | Microsoft Power BI |

## Project Structure

```text
App-User-Behavior-Segmentation/
├── app_user_behavior.py
├── App_User_Behavior_Segmentation.pbix
├── app_user_behavior_dataset.csv
├── Cleaned_Dataset.csv
├── requirements.txt
├── screenshots/
│   └── dashboard_overview.png
└── README.md
```

## Getting Started

### Prerequisites

- Python 3.10+ with pandas 3.x (the script uses `select_dtypes(include=["str"])`)
- Power BI Desktop

### Installation

```bash
git clone https://github.com/<your-username>/App-User-Behavior-Segmentation.git
cd App-User-Behavior-Segmentation
python -m pip install -r requirements.txt
```

### Run the project

1. Place `app_user_behavior_dataset.csv` in the project folder, or update its path in `app_user_behavior.py`.
2. Run the script to clean the data, compare the models, train the final model and profile the segments:

   ```bash
   python app_user_behavior.py
   ```

3. The segmented users are saved as `Cleaned_Dataset.csv`.
4. Open `App_User_Behavior_Segmentation.pbix` in Power BI Desktop and point the data source to `Cleaned_Dataset.csv` if prompted.

## Workflow

```mermaid
flowchart LR
   A[Raw CSV Dataset] --> B[Python Data Cleaning<br/>and Feature Scaling]
   B --> C[Model Comparison<br/>K-Means vs Agglomerative]
   C --> D[Final K-Means<br/>k = 4]
   D --> E[Segment Profiling<br/>and Naming]
   E --> F[Cleaned CSV<br/>with segments]
   F --> G[Power BI Dashboard]
```

## Dataset

| Dataset Details | Details |
| --- | --- |
| **Raw Size** | 50,000 users, 25 columns |
| **Segmented Size** | 50,000 users, 28 columns |
| **Features Used for Clustering** | 17 numeric behaviour features |
| **Countries** | India, USA, UK, Canada, Australia, Germany, Singapore |
| **Devices** | Android, iOS, Web |
| **Subscriptions** | Free, Basic, Premium |
| **Marketing Sources** | Organic, Google Ads, Referral, Facebook Ads, Email Campaign |

## Data Cleaning & Feature Engineering

The cleaning process fills the missing `rating_given` values (about 10% of rows) with the median, standardises text columns (trim spaces, Title Case) and checks for duplicate rows and user IDs (none found). `user_id`, `engagement_score` and `churn_risk_score` are excluded from clustering, so the two scores can be used afterwards to profile the segments without circular logic. The remaining 17 numeric features are scaled with `StandardScaler`. These derived fields are created:

| Column | Definition |
|---|---|
| `cluster` | K-Means cluster number (0–3) for each user |
| `score` | Activity score: sessions, session length, daily minutes, feature clicks and notifications opened, minus days since last login (all standardised) |
| `segment` | Cluster name, assigned by ranking clusters on average `score`: High Engagement, Moderate Engagement, Occasional, or Low Engagement / At-Risk |

## Modelling

K-Means and Agglomerative (Ward) clustering are compared for k = 2 to 7 using silhouette, Davies-Bouldin and Calinski-Harabasz scores. Agglomerative cannot run on all 50,000 users, so both models are scored on the same 8,000-user sample. K-Means is trained on all users.

| Result | Detail |
|---|---|
| **Best model** | K-Means: better than Agglomerative on all three metrics for k = 3 to 7, and it scales to all 50,000 users |
| **Chosen k** | 4, matching the four business segments (the elbow curve shows no sharp bend) |
| **Cluster quality** | Low (silhouette about 0.06), so the segments overlap |
| **PCA (2 components)** | Explains about 12% of the variance, used for visualisation only |

| Segment | Users | Share |
|---|---|---|
| Occasional | 16,717 | 33.4% |
| High Engagement | 15,325 | 30.6% |
| Low Engagement / At-Risk | 9,512 | 19.0% |
| Moderate Engagement | 8,446 | 16.9% |

## Dashboard

The Power BI dashboard has a device-type filter (Android, iOS, Web) that controls every visual. It includes KPI cards for total users, premium subscription rate, average app rating, average daily active minutes, number of clusters, average churn risk and average engagement score. Charts show users by segment, segments by subscription type, churn risk by inactivity category and segment, users by marketing source, and the distribution of users by churn category and engagement category.

## Key Findings

- K-Means outperforms Agglomerative clustering for k = 3 to 7 and is the only model that scales to all users.
- Cluster separation is weak: silhouette scores are below 0.1 and the behaviour features are almost uncorrelated, so the segments overlap.
- Engagement score (about 65) and churn risk (about 0.50) are almost identical across all four segments.
- The segments differ mainly in crashes, support tickets and app version: every At-Risk user had at least one crash (1.36 per user on average), and every Moderate Engagement user raised at least one support ticket (1.11 on average).
- About 60% of users are still on app version 1.x, and about 88% of At-Risk users are on 1.x.
- India accounts for about 45% of users and India plus the USA for about 63%.
- Organic is the largest acquisition source (about 35%), followed by Google Ads (about 25%).
- About 40% of users are on a paid plan (Basic or Premium).

## Recommendations

- **High Engagement:** offer loyalty rewards and early access to paying users, and test premium upgrade offers for the Free users in this segment.
- **Moderate Engagement:** follow up proactively on support tickets and send personalised feature tips.
- **Occasional:** run re-engagement reminders and highlight unused features.
- **Low Engagement / At-Risk:** fix crash issues first, then run a retention offer and win-back campaign.
- **Product:** stabilise the app and encourage users to move from version 1.x to 2.x.
- **Marketing:** prioritise India and the USA and the Organic and Google Ads channels, and test the smaller Email Campaign channel.
- **Data:** collect richer behavioural data to improve segment separation, and add revenue data to measure value per segment.

## Author

**Makesh P**

[LinkedIn](https://www.linkedin.com/in/makesh-p-54759b2a9?utm_source=share_via&utm_content=profile&utm_medium=member_android) | [GitHub](https://github.com/Makesh-P)
