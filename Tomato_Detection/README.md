# Tomato Detection

## Dataset

You need to download the dataset from [Kaggle - Tomato Detect Dataset](https://www.kaggle.com/datasets/nexuswho/tomato-detect/data).

After downloading, extract and place it inside a folder called `dataSet`.

## Folder Structure

```
Tomato_Detection/
├── README.md
├── dataSet/
│   ├── data.yaml
│   ├── test/
│   │   ├── images/
│   │   └── labels/
│   ├── train/
│   │   ├── images/
│   │   └── labels/
│   └── val/
│       ├── images/
│       └── labels/
└── src/
    ├── kmeans/
    │   ├── KMeansCluster.py
    │   └── main.py
    ├── logisticRegression/
    │   ├── LogisticRegression.py
    │   └── main.py
    ├── preprocessing/
    │   └── preprocessing.py
    └── utils/
        └── data_loader.py
```
