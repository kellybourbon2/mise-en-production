# Credit Card Fraud Detection – (Mise en production course)

## Context

This project was carried out as part of the ENSAE course on *Mise en Production de projets de Data Science*. It follows the MLOps track and enables the deployment of a Machine Learning model.

This project focuses on the detection of fraudulent credit card transactions. It is important that credit card companies are able to recognize fraudulent credit card transactions so that customers are not charged for items that they did not purchase.

Dataset link: -->  https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud 

This dataset contains transactions made by credit cards in September 2013 by European cardholders.
It presents transactions that occurred in two days, where we have 492 frauds out of 284,807 transactions. 

Unfortunately, due to confidentiality issues, original features and background information about the data are not provided.
It contains only numerical input variables which are the result of a PCA transformation.  Features V1, V2, … V28 are the principal components obtained with PCA, the only features which have not been transformed with PCA are 'Time' and 'Amount'. Feature 'Time' contains the seconds elapsed between each transaction and the first transaction in the dataset. The feature 'Amount' is the transaction Amount, this feature can be used for example-dependant cost-sensitive learning. Feature 'Class' is the response variable and it takes value 1 in case of fraud and 0 otherwise. The dataset is highly unbalanced, the positive class (frauds) account for 0.172% of all transactions.

## Starting Point

For evaluation purposes, the initial state of the project, as it existed before the developments carried out for this course, is available on the [`init`](https://github.com/mathis-dumont/mise-en-production/tree/init) branch.

This branch represents our starting point and allows the grader to assess the progression of the project rather than its final state alone.

## Website

The output of the project is directly available on the website : 

https://mathis-dumont.github.io/mise-en-production/

It allows to test the Machine Learning model with different values for the features, and to predict a probability of fraud for a transaction. 


## Script Overview : 

This project requires access to **Onyxia – SSPCloud Datalab**, as well as a **VSCode-Python** service running for less than 5 days, in order to access the data stored on S3 at : `s3://remiguy/diffusion/mep/data/raw/creditcard.parquet`

- Open a terminal and set dependencies and configuration with :
```bash
git clone https://github.com/mathis-dumont/mise-en-production.git  # If not done yet
cd mise-en-production
bash install.sh
```

- You can load the data in your own S3 bucket by filling the below file: 
```bash
cp .env_example .env
```
>You can go on Onyxia: Mon Compte > Connection au Stockage to find these credentials

These variables are loaded automatically in the code thanks to python-dotenv.

- If you want to add some new features to the developement repertory, please make sure to respect our standards in term of code, by installing the following pre-commit hook: 

```bash
uv run pre-commit install 
```

### Tree

```
├── Dockerfile                              # Containerisation (API)
├── index.qmd                               # Interactive web app (Quarto)
├── install.sh                              # Environment setup script
├── LICENSE                                 # Project license
├── notebooks/                              # Exploration & prototyping
├── pyproject.toml                          # Project dependencies
├── _quarto.yml                             # Quarto website configuration
├── README.md                               # Project overview & usage
├── report/                                 # Project report
│   └── fraud_detection_report.pdf
├── src/                                    # Source code
│   ├── credit_fraud/                       # Core package (ML + API)
│   └── models/                             # Trained model artifacts
├── styles.css                              # Website styling
├── uv.lock                                 # Dependency lock file
└── .github/
    └── workflows/                          # CI/CD pipelines (GitHub Actions)
```

### API

The project exposes a REST API built with FastAPI, allowing users to interact with the fraud detection model in real time.

The API provides a `/predict` endpoint that takes as input a set of transaction features (V1 to V28, scaled_amount, scaled_time) and returns the predicted probability of fraud, along with a binary decision (ALLOW or BLOCK) based on a threshold.

The API is deployed on Kubernetes and publicly accessible at: https://fraud-detection.lab.sspcloud.fr

Interactive documentation is available at: https://fraud-detection.lab.sspcloud.fr/docs


### DockerHub

The application is containerized using Docker to ensure reproducibility and ease of deployment across environments. A Docker image is built from the project source code, including the API and its dependencies, and pushed to DockerHub.

This image is then used by Kubernetes to deploy the application in a consistent and scalable way. 

Each update to the application requires rebuilding and pushing a new version of the image. A tag can be add to specify a version to the last commit with : 

```bash
git tag -a v*.*.* -m "comment"
git push --tags
```

Note that the image is pused through the following Dockerhub: *remiguy/mise-en-prod-fraud*
If you want to change the destination dockerhub, you can change the image path in `.github/worfklows.prod.yml`. Then, you should change the dockerhub credentials with the new ones in the Github Actions secrets of the project (DOCKERHUB_USERNAME_FRAUD and DOCKERHUB_TOKEN_FRAUD).

### Deployment (GitOps)

The deployment of the app is managed via the public repo GitOps : https://github.com/remi-guy/mise-en-production-deployment.git

```
.
├── deployment
│   ├── deployment.yaml
│   ├── ingress.yaml
│   └── service.yaml
└── mise-en-production.yaml
```

This repository contains all Kubernetes configuration files (Deployment, Service, Ingress), which serves as the single source of truth for the infrastructure.

Any change to the application or its configuration is performed through Git (commit and push). To do so, change the desire version with the associated tag in the `deployment.yaml` file. Then, the deployment is automatically updated to reflect the desired state defined in the repository.


### ArgoCD

Deployment to the Kubernetes cluster is managed using ArgoCD.

ArgoCD continuously monitors the Git repository and automatically synchronizes the cluster state with the configuration defined in the deployment files. When changes are pushed to the repository, ArgoCD detects them and applies the updates to the cluster.


## About the ML model

The fraud detection model is based on an **XGBoost classifier**, a powerful gradient boosting algorithm well-suited for tabular data and imbalanced classification problems.

Given the strong class imbalance in the dataset (very few fraudulent transactions), a cost-sensitive learning approach is used by setting the `scale_pos_weight` parameter. This increases the penalty for misclassifying fraudulent transactions and improves the model’s ability to detect rare events.

The model is trained within a scikit-learn pipeline, including preprocessing steps such as robust scaling of numerical features (`Amount` and `Time`) to handle outliers.

To ensure reliable performance, the model is evaluated using:

- a stratified train/test split
- cross-validation
- metrics adapted to imbalanced data (Recall, Precision, F1-score, ROC-AUC, PR-AUC)

Hyperparameters are optimized using `RandomizedSearchCV`, with a focus on maximizing the PR-AUC, which is more informative than ROC-AUC in highly imbalanced settings.

Finally, the decision threshold is selected based on the precision-recall trade-off, allowing the model to balance:

- security risk (missed frauds)
- customer experience (false positives)
