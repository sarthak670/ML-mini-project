# Academic Paper Abstract Clustering using K-Means Algorithm
# -----------------------------------------------------------
# Developed as a Mini Project

import pandas as pd
import matplotlib.pyplot as plt
# import seaborn as sns
# from sklearn.feature_extraction.text import TfidfVectorizer
# from sklearn.cluster import KMeans
# from sklearn.decomposition import PCA

# -----------------------------------------------------------
# 1. Create a Synthetic Dataset of Research Paper Abstracts
# -----------------------------------------------------------
data = {
    'Title': [
        "Deep Learning for Image Recognition",
        "Advances in Quantum Computing",
        "Blockchain for Secure Transactions",
        "Neural Networks for Natural Language Processing",
        "Genetic Algorithms in Optimization",
        "Quantum Entanglement and Communication",
        "Machine Learning in Healthcare",
        "Cybersecurity Threat Detection using AI",
        "Cryptocurrency Market Analysis",
        "Big Data Analytics for Business Intelligence",
        "Robotics and Automation in Manufacturing",
        "AI-driven Drug Discovery",
        "5G Networks and IoT Integration",
        "Renewable Energy Storage Solutions",
        "Climate Change Impact Prediction Models"
    ],
    'Abstract': [
        "This paper discusses how convolutional neural networks improve accuracy in large-scale image recognition tasks.",
        "We explore the potential of quantum bits and superposition in developing faster computational systems.",
        "A blockchain-based framework is proposed to ensure transparent and secure financial transactions.",
        "We present a new deep neural architecture for improving text classification and language understanding.",
        "This study uses genetic algorithms to optimize scheduling and resource allocation problems.",
        "An overview of how quantum entanglement enables faster and more secure communication protocols.",
        "We demonstrate the application of machine learning models in predicting diseases from patient records.",
        "Artificial intelligence methods are used to detect and prevent cybersecurity threats in real-time.",
        "This paper analyzes cryptocurrency market trends using predictive modeling and data mining techniques.",
        "We present a big data framework for analyzing business intelligence and decision-making processes.",
        "A review of the latest robotics automation technologies used in smart manufacturing systems.",
        "AI-driven models are utilized to accelerate the discovery of new pharmaceutical drugs.",
        "An in-depth study of 5G technology integration with Internet of Things for smart cities.",
        "This research focuses on improving renewable energy storage using advanced battery technologies.",
        "Machine learning techniques are applied to predict environmental changes and climate impact."
    ]
}

df = pd.DataFrame(data)

print("Sample Dataset:")
print(df.head())

# -----------------------------------------------------------
# 2. Convert Abstracts to TF-IDF Feature Vectors
# -----------------------------------------------------------
vectorizer = TfidfVectorizer(stop_words='english', max_features=500)
X = vectorizer.fit_transform(df['Abstract'])

# -----------------------------------------------------------
# 3. Apply K-Means Clustering
# -----------------------------------------------------------
k = 4  # Number of clusters
kmeans = KMeans(n_clusters=k, random_state=42)
kmeans.fit(X)
df['Cluster'] = kmeans.labels_

# -----------------------------------------------------------
# 4. Display Clustered Abstracts
# -----------------------------------------------------------
print("\nClustered Abstracts:")
for i in range(k):
    print(f"\nCluster {i}:")
    print(df[df['Cluster'] == i][['Title', 'Abstract']])

# -----------------------------------------------------------
# 5. Dimensionality Reduction (PCA) for Visualization
# -----------------------------------------------------------
pca = PCA(n_components=2, random_state=42)
reduced_data = pca.fit_transform(X.toarray())
df['x'] = reduced_data[:, 0]
df['y'] = reduced_data[:, 1]

# -----------------------------------------------------------
# 6. Visualize Clusters
# -----------------------------------------------------------
plt.figure(figsize=(10, 6))
sns.scatterplot(
    x='x', y='y', hue='Cluster', 
    palette='tab10', data=df, s=100
)
for i in range(df.shape[0]):
    plt.text(df['x'][i]+0.02, df['y'][i]+0.02, df['Title'][i], fontsize=8)
plt.title("K-Means Clustering of Academic Paper Abstracts")
plt.xlabel("PCA Component 1")
plt.ylabel("PCA Component 2")
plt.show()

# -----------------------------------------------------------
# 7. Print Keywords per Cluster (Top TF-IDF Words)
# -----------------------------------------------------------
def get_top_keywords_per_cluster(X, labels, vectorizer, n_terms=5):
    df_centers = pd.DataFrame(kmeans.cluster_centers_, columns=vectorizer.get_feature_names_out())
    for i, row in df_centers.iterrows():
        print(f"\nCluster {i} Top Keywords:")
        print(row.sort_values(ascending=False).head(n_terms))

get_top_keywords_per_cluster(X, df['Cluster'], vectorizer)
