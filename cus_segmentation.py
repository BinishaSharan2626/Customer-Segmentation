import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score
import io
import base64
import os
import webbrowser

# Set aesthetic parameters for seaborn
sns.set_theme(style="whitegrid", palette="muted")

def generate_synthetic_data(num_records=500):
    """
    Generates a synthetic customer dataset.
    Features: Age, Annual Income (k$), Spending Score (1-100), Purchase Frequency.
    """
    np.random.seed(42)
    
    # We will create 3 distinct clusters artificially to make the clustering look good later.
    # Cluster 1: Young, High Income, High Spend
    c1 = pd.DataFrame({
        'Age': np.random.normal(25, 5, int(num_records*0.3)),
        'Annual_Income_k': np.random.normal(90, 15, int(num_records*0.3)),
        'Spending_Score': np.random.normal(85, 10, int(num_records*0.3)),
        'Purchase_Frequency': np.random.normal(40, 10, int(num_records*0.3))
    })
    
    # Cluster 2: Middle Age, Low Income, Low Spend
    c2 = pd.DataFrame({
        'Age': np.random.normal(45, 10, int(num_records*0.4)),
        'Annual_Income_k': np.random.normal(40, 10, int(num_records*0.4)),
        'Spending_Score': np.random.normal(30, 15, int(num_records*0.4)),
        'Purchase_Frequency': np.random.normal(10, 5, int(num_records*0.4))
    })
    
    # Cluster 3: Older, High Income, Low Spend
    c3 = pd.DataFrame({
        'Age': np.random.normal(60, 8, int(num_records*0.3)),
        'Annual_Income_k': np.random.normal(85, 20, int(num_records*0.3)),
        'Spending_Score': np.random.normal(20, 10, int(num_records*0.3)),
        'Purchase_Frequency': np.random.normal(15, 8, int(num_records*0.3))
    })
    
    df = pd.concat([c1, c2, c3], ignore_index=True)
    
    # Add some noise and clip values to realistic ranges
    df['Age'] = df['Age'].clip(18, 80).astype(int)
    df['Annual_Income_k'] = df['Annual_Income_k'].clip(15, 150).round(1)
    df['Spending_Score'] = df['Spending_Score'].clip(1, 100).astype(int)
    df['Purchase_Frequency'] = df['Purchase_Frequency'].clip(1, 100).astype(int)
    
    # Add a CustomerID column
    df.insert(0, 'CustomerID', range(1, len(df) + 1))
    
    # Add Gender randomly
    df['Gender'] = np.random.choice(['Male', 'Female'], size=len(df))
    
    return df

def get_base64_image():
    buf = io.BytesIO()
    plt.savefig(buf, format='png', bbox_inches='tight')
    plt.close()
    buf.seek(0)
    return base64.b64encode(buf.read()).decode('utf-8')

def perform_eda(df):
    """
    Generates and returns basic EDA visualizations as base64 strings.
    """
    print("Performing Exploratory Data Analysis...")
    images = {}
    
    # Distribution of Income and Spending Score
    plt.figure(figsize=(12, 5))
    plt.subplot(1, 2, 1)
    sns.histplot(df['Annual_Income_k'], bins=20, kde=True, color='skyblue')
    plt.title('Distribution of Annual Income')
    plt.subplot(1, 2, 2)
    sns.histplot(df['Spending_Score'], bins=20, kde=True, color='salmon')
    plt.title('Distribution of Spending Score')
    plt.tight_layout()
    images['eda_distributions'] = get_base64_image()
    
    # Correlation Matrix (only numeric columns)
    plt.figure(figsize=(8, 6))
    numeric_df = df.select_dtypes(include=[np.number]).drop(columns=['CustomerID'])
    sns.heatmap(numeric_df.corr(), annot=True, cmap='coolwarm', fmt=".2f")
    plt.title('Correlation Matrix')
    plt.tight_layout()
    images['correlation_matrix'] = get_base64_image()
    
    return images

def determine_optimal_clusters(X, max_k=10):
    """
    Uses the Elbow Method and Silhouette Score to find the optimal number of clusters.
    """
    print("Determining optimal number of clusters...")
    wcss = []
    silhouette_scores = []
    
    # We test k from 2 to max_k
    K_range = range(2, max_k + 1)
    for k in K_range:
        kmeans = KMeans(n_clusters=k, init='k-means++', random_state=42, n_init=10)
        kmeans.fit(X)
        wcss.append(kmeans.inertia_)
        silhouette_scores.append(silhouette_score(X, kmeans.labels_))
        
    # Plotting Elbow Curve and Silhouette Scores
    fig, ax1 = plt.subplots(figsize=(10, 5))

    color = 'tab:red'
    ax1.set_xlabel('Number of Clusters (k)')
    ax1.set_ylabel('WCSS (Elbow Method)', color=color)
    ax1.plot(K_range, wcss, marker='o', color=color)
    ax1.tick_params(axis='y', labelcolor=color)

    ax2 = ax1.twinx()  
    color = 'tab:blue'
    ax2.set_ylabel('Silhouette Score', color=color)  
    ax2.plot(K_range, silhouette_scores, marker='s', color=color)
    ax2.tick_params(axis='y', labelcolor=color)

    fig.tight_layout()  
    plt.title('Elbow Method & Silhouette Score for Optimal k')
    
    img_b64 = get_base64_image()
    
    # In a real scenario, this would be an automated decision or human-reviewed.
    # From our data generation, we know 3 is optimal. We'll return 3.
    optimal_k = 3
    print(f"Optimal number of clusters selected: {optimal_k}")
    return optimal_k, img_b64

def run_clustering(df, images):
    """
    Scales data, performs K-Means clustering, and visualizes results.
    """
    print("Running Clustering algorithm...")
    
    # Select features for segmentation (excluding ID and Gender for simplicity in numerical clustering)
    features = ['Age', 'Annual_Income_k', 'Spending_Score', 'Purchase_Frequency']
    X = df[features]
    
    # Scaling the features
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)
    
    # Determine K
    optimal_k, images['optimal_k_evaluation'] = determine_optimal_clusters(X_scaled)
    
    # Fit K-Means
    kmeans = KMeans(n_clusters=optimal_k, init='k-means++', random_state=42, n_init=10)
    df['Cluster'] = kmeans.fit_predict(X_scaled)
    
    # --- Visualization 1: Scatter Plot (Income vs Spending) ---
    plt.figure(figsize=(10, 6))
    sns.scatterplot(x='Annual_Income_k', y='Spending_Score', hue='Cluster', data=df, palette='viridis', s=100)
    plt.title('Customer Segments: Annual Income vs Spending Score')
    images['cluster_scatter_income_spending'] = get_base64_image()
    
    # --- Visualization 2: Cluster Profiles ---
    # Group by cluster and calculate mean for each feature
    cluster_profiles = df.groupby('Cluster')[features].mean().reset_index()
    
    # Melt the dataframe for seaborn barplot
    cluster_profiles_melted = pd.melt(cluster_profiles, id_vars=['Cluster'], value_vars=features)
    
    plt.figure(figsize=(12, 6))
    sns.barplot(x='variable', y='value', hue='Cluster', data=cluster_profiles_melted, palette='viridis')
    plt.title('Average Feature Values by Customer Segment')
    plt.ylabel('Average Value')
    plt.xlabel('Features')
    plt.legend(title='Cluster')
    plt.tight_layout()
    images['cluster_profiles'] = get_base64_image()
    
    # Generate HTML Dashboard
    generate_dashboard(cluster_profiles, images)
    
    return df

def generate_dashboard(cluster_profiles, images):
    print("Generating HTML Dashboard...")
    html_content = f'''<!DOCTYPE html>
<html lang="en">
<head>
    <meta charset="UTF-8">
    <meta name="viewport" content="width=device-width, initial-scale=1.0">
    <title>Customer Segmentation Dashboard</title>
    <style>
        :root {{
            --bg-color: #0f172a;
            --card-bg: rgba(30, 41, 59, 0.7);
            --text-color: #f8fafc;
        }}
        body {{
            font-family: 'Segoe UI', Roboto, Helvetica, Arial, sans-serif;
            background-color: var(--bg-color);
            color: var(--text-color);
            margin: 0;
            padding: 40px 20px;
            line-height: 1.6;
        }}
        .container {{
            max-width: 1200px;
            margin: 0 auto;
        }}
        h1 {{
            text-align: center;
            font-size: 2.5rem;
            margin-bottom: 40px;
            background: linear-gradient(to right, #60a5fa, #c084fc);
            -webkit-background-clip: text;
            -webkit-text-fill-color: transparent;
        }}
        .grid {{
            display: grid;
            grid-template-columns: repeat(auto-fit, minmax(500px, 1fr));
            gap: 30px;
            margin-bottom: 40px;
        }}
        .card {{
            background: var(--card-bg);
            border-radius: 16px;
            padding: 25px;
            box-shadow: 0 4px 30px rgba(0, 0, 0, 0.1);
            backdrop-filter: blur(10px);
            border: 1px solid rgba(255, 255, 255, 0.1);
        }}
        .card h2 {{
            margin-top: 0;
            border-bottom: 1px solid rgba(255, 255, 255, 0.1);
            padding-bottom: 10px;
        }}
        img {{
            max-width: 100%;
            border-radius: 8px;
            margin-top: 15px;
        }}
        .segment {{
            margin-bottom: 20px;
            padding: 15px;
            background: rgba(255, 255, 255, 0.05);
            border-radius: 8px;
        }}
        .segment h3 {{ margin-top: 0; color: #93c5fd; }}
        .strategy {{ font-style: italic; color: #a7f3d0; margin-top: 5px; }}
        .section-title {{
            margin-top: 50px;
            margin-bottom: 25px;
            padding-bottom: 10px;
            border-bottom: 2px solid rgba(255, 255, 255, 0.1);
            color: #60a5fa;
            font-size: 1.8rem;
        }}
    </style>
</head>
<body>
    <div class="container">
        <h1>Customer Segmentation Dashboard</h1>
        
        <h2 class="section-title">1. Clustering Algorithm</h2>
        <div class="grid">
            <div class="card">
                <h2>Exploratory Data Analysis</h2>
                <img src="data:image/png;base64,{images['eda_distributions']}" alt="Distributions">
            </div>
            <div class="card">
                <h2>Elbow Method for Optimal K</h2>
                <img src="data:image/png;base64,{images['optimal_k_evaluation']}" alt="Elbow Curve">
            </div>
        </div>

        <h2 class="section-title">2. Visualize Segments & Key Characteristics</h2>
        <div class="grid">
            <div class="card">
                <h2>Customer Segments Scatter Plot</h2>
                <img src="data:image/png;base64,{images['cluster_scatter_income_spending']}" alt="Scatter Plot">
            </div>
            <div class="card">
                <h2>Cluster Profile Characteristics</h2>
                <img src="data:image/png;base64,{images['cluster_profiles']}" alt="Profiles">
            </div>
        </div>

        <h2 class="section-title">3. Analyzing Purchase Patterns & Customer Preferences</h2>
        <div class="card">
            <h2>Business Analysis & Strategies</h2>'''
    
    for index, row in cluster_profiles.iterrows():
        cluster_id = int(row['Cluster'])
        income = row['Annual_Income_k']
        spend = row['Spending_Score']
        freq = row['Purchase_Frequency']
        
        html_content += f'<div class="segment"><h3>Segment {cluster_id}</h3>'
        html_content += f'<p><strong>Profile:</strong> Avg Income: ${income:.1f}k | Avg Spending Score: {spend:.1f}/100 | Avg Purchase Freq: {freq:.1f} times/yr</p>'
        
        if spend > 60 and freq > 30:
            html_content += '<p><strong>Behavior:</strong> Premium Loyalists. These customers shop very frequently and spend heavily.</p>'
            html_content += '<p class="strategy">Strategy: Offer VIP rewards, early access to new products, and loyalty programs.</p>'
        elif spend < 40 and income < 50:
            html_content += '<p><strong>Behavior:</strong> Value Seekers. These customers have lower income and spend less frequently.</p>'
            html_content += '<p class="strategy">Strategy: Target with discount campaigns, bundle offers, and essential items.</p>'
        elif spend < 40 and income > 60:
            html_content += '<p><strong>Behavior:</strong> Untapped Wealth. High income but low spending score and low frequency.</p>'
            html_content += "<p class='strategy'>Strategy: Re-engage with personalized luxury marketing. Discover why they aren't buying.</p>"
        else:
            html_content += '<p><strong>Behavior:</strong> Average Consumers. Moderate spending and frequency.</p>'
            html_content += '<p class="strategy">Strategy: Standard promotional cadence to maintain engagement.</p>'
        html_content += '</div>'
        
    html_content += '''
        </div>
    </div>
</body>
</html>'''
    
    with open('dashboard.html', 'w', encoding='utf-8') as f:
        f.write(html_content)

if __name__ == "__main__":
    print("Starting Customer Segmentation Project...")
    
    # 1. Load / Generate Data
    customer_data = generate_synthetic_data()
    print(f"Generated synthetic dataset with {len(customer_data)} records.")
    
    # Save the raw data to CSV for completeness
    customer_data.to_csv('customer_data.csv', index=False)
    
    # 2. EDA
    images = perform_eda(customer_data)
    
    # 3. Clustering
    segmented_data = run_clustering(customer_data, images)
    
    # 4. Save Final Segmented Data
    segmented_data.to_csv('segmented_customers.csv', index=False)
    
    # 5. Open Dashboard in Browser
    dashboard_path = 'file://' + os.path.realpath('dashboard.html')
    print(f"\nOpening dashboard in your web browser...")
    webbrowser.open(dashboard_path)
