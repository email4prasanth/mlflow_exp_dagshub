## water_gb.py

- The code is taken form the data collection to model evaulation.
- Included mlflow for local logging.
    - mlflow.set_tracking_uri('http://localhost:5000')
    - create experiment name and add mlflow.set_experiment("water_flow_gb")
    - Above the model add with mlflow.start_run()
    - Import library matplotlib, sns, confusion matrix
    - the above will store the artifacts (model, performance metrics)
- To get the shared logging update to dagshub
    - mlflow.set_tracking_uri("https://dagshub.com/email4prasanth/mlflow_exp_dagshub.mlflow")
    - import dagshub
    - dagshub.init(repo_owner='email4prasanth', repo_name='mlflow_exp_dagshub', mlflow=True)

## water_gb_dataset_mlflow.py
- To the above code **water_gb.py**, test the dataset track.
- update the mlflow.set_tracking_uri('http://localhost:5000')
- make the **processd data** dataset in mlflow accept format

### logging
- mlflow.log_metric(key, value)
- mlflow.log_param(key, value)
- mlflow.log_artifact("confusion_matrics.png")
- train_df = mlflow.data.from_pandas(train_processed_data)
- mlflow.log_input(train_df)
- mlflow.set_tag("author", "prasanth")

## water_gb_dataset_mlflow_autolog.py
- to log all metrics just comment out all mlflow.*, just use mlflow.autolog().
- pros can get all the metrics, params, artifacts
- cons with default name **model**
## water_gb_dataset_dagshub.py
```sh
import mlflow
mlflow.set_tracking_uri("https://dagshub.com/email4prasanth/mlflow_exp_dagshub.mlflow")
mlflow.set_experiment("water_flow_gb_dataset")
import dagshub
dagshub.init(repo_owner='email4prasanth', repo_name='mlflow_exp_dagshub', mlflow=True)
```