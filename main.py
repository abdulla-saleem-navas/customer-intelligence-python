"""Customer Intelligence - segmentation with Pandas and Scikit-learn."""
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler

def segment_customers(csv_path="customers.csv", clusters=3):
    df = pd.read_csv(csv_path)
    features = df.select_dtypes(include="number").fillna(0)
    scaled = StandardScaler().fit_transform(features)
    df["segment"] = KMeans(n_clusters=clusters, random_state=42, n_init=10).fit_predict(scaled)
    return df

if __name__ == "__main__":
    print(segment_customers().groupby("segment").size())
