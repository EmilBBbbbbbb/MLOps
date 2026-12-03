import mlflow.pytorch

model = mlflow.pytorch.load_model("models:/mnist-cnn@champion")
