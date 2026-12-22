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
