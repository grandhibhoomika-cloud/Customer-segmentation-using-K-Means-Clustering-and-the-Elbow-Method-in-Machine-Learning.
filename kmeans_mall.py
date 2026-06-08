import pandas as pd
import matplotlib.pyplot as plt
from sklearn.cluster import KMeans

# Load Dataset
df = pd.read_csv("Mall_Customers.csv")

print("First 5 Rows:")
print(df.head())

print("\nDataset Shape:")
print(df.shape)

# Select Features
X = df[['Annual Income (k$)', 'Spending Score (1-100)']]

# Remove Missing Values
X = X.dropna()

print("\nMissing Values:")
print(X.isnull().sum())

# ==========================
# ELBOW METHOD
# ==========================
wcss = []

for i in range(1, 11):
    kmeans = KMeans(
        n_clusters=i,
        random_state=42,
        n_init=10
    )

    kmeans.fit(X)

    wcss.append(kmeans.inertia_)

# Plot Elbow Graph
plt.figure(figsize=(8,5))
plt.plot(range(1,11), wcss, marker='o')

plt.xlabel("Number of Clusters (K)")
plt.ylabel("WCSS")
plt.title("Elbow Method")

plt.show()

# ==========================
# FINAL MODEL
# ==========================
kmeans = KMeans(
    n_clusters=5,
    random_state=42,
    n_init=10
)

y_kmeans = kmeans.fit_predict(X)

# Add Cluster Column
X["Cluster"] = y_kmeans

print("\nClustered Data:")
print(X.head())

# ==========================
# VISUALIZATION
# ==========================
plt.figure(figsize=(8,5))

plt.scatter(
    X["Annual Income (k$)"],
    X["Spending Score (1-100)"],
    c=X["Cluster"]
)

plt.xlabel("Annual Income (k$)")
plt.ylabel("Spending Score (1-100)")
plt.title("Customer Segmentation using K-Means")

plt.show()
print("\nFirst 5 Rows with Cluster:")
print(X.head())

print("\nCustomers in Each Cluster:")
print(X["Cluster"].value_counts())