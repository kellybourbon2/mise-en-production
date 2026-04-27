# Final Assessment

Overall, this is a strong and well-structured project that demonstrates good software engineering and MLOps practices:

- modular codebase
- Git collaboration
- CI/CD pipelines
- Dockerization
- GitOps deployment in an external repertory
- reproducible model training 

The main areas for improvement would be:

- experiment tracking with MLflow
- better environment-variable management (.env)
- externalized model artifact storage
- stronger onboarding documentation to change the Dockerfile credentials, image destination, ...
- automated lint/ruff through pre-commit hooks


# Global Appreciation of the Project

## 1. Repository Organization

- The repository is generally well structured, with a modular organization. Data loading has been externalized to S3, which is a strong design choice.
- However, the `src/models` folder still contains model artifacts in `.joblib` format. These files can be heavy and would be better stored externally, either in an S3 bucket or through a model registry such as MLflow.
- The file `src/config/settings.py` appears to be a central component of the project, as it manages:
  - data-loading settings (username, endpoint URL, file path, etc.)
  - trained model parameters
  - hyperparameter search spaces

  Given its importance, it could have been highlighted more clearly in the `README.md`.

- A `.env` file could also have been introduced to store environment-specific variables, with `python-dotenv` used to load them dynamically.

---

## 2. Data Loading

- The use of DuckDB is particularly relevant, as it helps optimize data processing and querying for the relatively large dataset loaded (284,807 rows).
- The current S3 path (s3://remiguy/diffusion/mep/data/raw/creditcard.parquet) is too specific and not easily reusable by collaborators who may want to run the pipeline on their own machines or buckets.
A better approach would be to define these parameters in a .env file, for example:
```  
S3_BUCKET=my-bucket
S3_ENDPOINT=...
S3_FILEPATH=data/raw/creditcard.parquet
```  
and load them through python-dotenv.
- In addition, no guidance is provided regarding the need for credentials such as session_token, access_key_id, and secret_access_key, which are required to load data from S3 when we are in a local VSCode (not on Onyxia) for example.

## 3. Dependency Management
- The use of pyproject.toml together with uv is an excellent choice, as it simplifies dependency management and compatibility resolution.
- The presence of an `install.sh` script is useful because it handles both Python dependencies and required system binaries. 
However, since the README.md specifies the use of a VSCode service on Onyxia, and Onyxia environments already include Python and tools such as uv, this installation script may not be essential in that context.
In practice, the pyproject.toml file alone would likely have been sufficient.

## 4. API
It is a good practice to provide separate links for the API itself and for its documentation.
However, only the documentation website appears to work correctly:
https://mathis-dumont.github.io/mise-en-production/
The public application link:
https://fraud-detection.lab.sspcloud.fr seems stuck on the message "API running", which suggests a deployment or frontend issue.

## 5. Docker
- The README.md clearly explains how to build a new Docker image in the development repository with a specific tag, which is helpful.
- However, no explanation is provided regarding how to configure DockerHub credentials (secrets and variables) in GitHub Actions. It would also have been useful to explain how another user could redirect the image to their own DockerHub repository.
- In the ` github/workflow/prod.yml` and in Github Actions: the DOCKERHUB_USERNAME is set as a secret, while in reality it's a variable (*remiguy*)

## 6. GitOps
- Having a separate GitOps repository is a very relevant architectural decision.
- CD is well implemented, with the latest application version (v2.0.0) referenced in deployment.yaml for Kubernetes.
- The mise-en-production.yaml file is also correctly configured for Argo CD. However, documentation could be improved by explaining how a new user could adapt this configuration to deploy the project locally (for example, by changing the *user-namespace* in the deployment.yaml file in GitOps repertory).

## 7. Good Coding and Git Practices
- Many pull requests were created by the collaborators, which reflects a healthy collaborative workflow.
- Six Git tags are available to track the successive API versions developed in the development repository, along with their associated Docker image tags.This is particularly useful, as it allows any previous version to be redeployed through the GitOps repository.
- The README.md also explains how to update the image version inside the GitOps deployment.yaml.
- The pyproject.toml indicates that Ruff and Pylint were used during development. However, new contributors are not automatically required to follow these standards.
A `.pre-commit-config.yaml` setup could have been added so that linting and formatting checks run automatically before each commit.

## 8. CI/CD
- CD is well handled through the GitOps repository, where deployment.yaml points to the latest Docker image tag (v2.0.0).
- Two CI pipelines are also in place:
    - Docker image build and push
    - Website publication with Quarto
These workflows are correctly organized under .github/workflows.

## 9. Model Training
- The different stages of model development (training, hyperparameter tuning, evaluation, etc.) are clearly separated into dedicated files under src/.
- The use of RandomizedSearchCV is a strong choice, as it provides a robust and transparent tuning process.
- Hyperparameters are centralized in config/settings.py, which improves reproducibility and maintainability.
- The main.py file orchestrates the full pipeline (data loading, preprocessing, training, evaluation, model saving)
- **MLflow** could have been added to track experiments, metrics, and model versions more effectively.
- Finally, the trained model is currently saved locally with: joblib.dump(artifact, "src/models/model.joblib"). A better approach would be to store artifacts externally in S3 for example.

