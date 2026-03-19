# ----------------------------------------
# Customer Segmentation using RFM + KMeans
# ----------------------------------------

import pandas as pd
import matplotlib.pyplot as plt
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans

# -----------------------------
# Load Dataset
# -----------------------------
df = pd.read_csv("data.csv", encoding='latin1')

print("Initial shape:", df.shape)

# -----------------------------
# Data Cleaning
# -----------------------------
df = df.dropna(subset=["CustomerID"])

df = df[(df["Quantity"] > 0) & (df["UnitPrice"] > 0)]

df["InvoiceDate"] = pd.to_datetime(df["InvoiceDate"])

print("After cleaning:", df.shape)

# -----------------------------
# Feature Engineering
# -----------------------------
df["TotalPrice"] = df["Quantity"] * df["UnitPrice"]

# -----------------------------
# RFM Calculation
# -----------------------------
snapshot_date = df["InvoiceDate"].max() + pd.Timedelta(days=1)

rfm = df.groupby("CustomerID").agg({
    "InvoiceDate": lambda x: (snapshot_date - x.max()).days,
    "InvoiceNo": "nunique",
    "TotalPrice": "sum"
})

rfm.columns = ["Recency", "Frequency", "Monetary"]

print("\nRFM preview:")
print(rfm.head())

# -----------------------------
# Scaling
# -----------------------------
scaler = StandardScaler()
rfm_scaled = scaler.fit_transform(rfm)

# -----------------------------
# Elbow Method
# -----------------------------
wcss = []

for k in range(1, 11):
    kmeans = KMeans(n_clusters=k, random_state=42, n_init=10)
    kmeans.fit(rfm_scaled)
    wcss.append(kmeans.inertia_)

plt.figure()
plt.plot(range(1, 11), wcss, marker='o')
plt.title("Elbow Method")
plt.xlabel("Number of Clusters")
plt.ylabel("WCSS")
plt.savefig("elbow_method.png")
plt.close()

# -----------------------------
# KMeans Clustering
# -----------------------------
kmeans = KMeans(n_clusters=4, random_state=42, n_init=10)
rfm["Cluster"] = kmeans.fit_predict(rfm_scaled)

print("\nClustering done")

# -----------------------------
# Segment Labelling
# -----------------------------
def assign_segment(x):
    if x == 0:
        return "High Value"
    elif x == 1:
        return "Regular"
    elif x == 2:
        return "Low Value"
    else:
        return "At Risk"

rfm["Segment"] = rfm["Cluster"].apply(assign_segment)

print("\nSegment Distribution:")
print(rfm["Segment"].value_counts())

# -----------------------------
# Save Output
# -----------------------------
rfm.to_csv("customer_segments.csv")

print("\nCSV file saved")

# -----------------------------
# Graphs (Visualization)
# -----------------------------

# 1. Segment Distribution
plt.figure()
rfm["Segment"].value_counts().plot(kind="bar")
plt.title("Customer Segments Count")
plt.xlabel("Segment")
plt.ylabel("Number of Customers")
plt.xticks(rotation=20)
plt.savefig("segment_distribution.png")
plt.close()

# 2. Recency vs Monetary
plt.figure()
plt.scatter(rfm["Recency"], rfm["Monetary"], c=rfm["Cluster"])
plt.title("Customer Clusters")
plt.xlabel("Recency")
plt.ylabel("Monetary")
plt.savefig("cluster_plot.png")
plt.close()

# 3. Revenue by Segment
revenue = rfm.groupby("Segment")["Monetary"].sum()

plt.figure()
revenue.plot(kind="bar")
plt.title("Revenue by Segment")
plt.xlabel("Segment")
plt.ylabel("Total Revenue")
plt.xticks(rotation=20)
plt.savefig("revenue_by_segment.png")
plt.close()

print("\nAll graphs saved successfully")