# Customer Segmentation using RFM Analysis and K-Means Clustering

## 📌 Problem Statement

In today’s competitive market, businesses often struggle to understand their customers’ behavior and identify high-value customers. Without proper segmentation, it becomes difficult to target customers effectively, improve retention, and increase revenue.

This project aims to segment customers based on their purchasing behavior using RFM (Recency, Frequency, Monetary) analysis and apply machine learning techniques to group similar customers together.

---

## 📊 Project Overview

The objective of this project is to analyze customer transaction data and divide customers into meaningful segments. These segments help businesses make data-driven decisions such as targeted marketing, customer retention strategies, and revenue optimization.

---

## 🛠 Tools & Technologies Used

* Python (Pandas, NumPy, Matplotlib, Seaborn)
* Scikit-learn (K-Means Clustering)
* Power BI (Dashboard & Visualization)

---

## ⚙️ Steps Performed

* Data cleaning and preprocessing
* Feature engineering (Total Price calculation)
* RFM (Recency, Frequency, Monetary) analysis
* Data scaling using StandardScaler
* Finding optimal clusters using Elbow Method
* Applying K-Means clustering
* Assigning customer segments
* Building interactive dashboard in Power BI

---

## 📈 Key Insights

* High-value customers contribute the majority of total revenue
* Regular customers form the largest segment
* At-risk customers show declining engagement
* Low-value customers have minimal purchase activity

---

## 📷 Dashboard Preview

![Dashboard](visuals/dashboard.png)

---

## 📁 Project Structure

```
customer-segmentation/
│
├── analysis.py
├── data.csv
├── customer_segments.csv
│
├── images/
│   ├── dashboard.png
│   ├── elbow_method.png
│   ├── cluster_plot.png
│
└── README.md
```

---

## 🚀 Conclusion

This project demonstrates how customer data can be transformed into meaningful insights using data analysis and machine learning. The segmentation helps businesses better understand their customers and design targeted strategies for growth.

---

## 💡 Future Improvements

* Use advanced clustering techniques (DBSCAN, Hierarchical Clustering)
* Deploy the model using a web application
* Add real-time data processing

---
