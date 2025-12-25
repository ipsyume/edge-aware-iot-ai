from simulation.controller import SmartHomeController
from models.train_model import train
from models.evaluate import evaluate
from explainability.feature_importance import plot_importance
from edge_inference.realtime_simulation import simulate_edge
import os





def main():
    controller = SmartHomeController()
    df = controller.run(720)

    model, X_test, y_test = train(df)
    acc = evaluate(model, X_test, y_test)

    plot_importance(model, X_test.columns.tolist())
    os.makedirs("outputs/reports", exist_ok=True)
    inference = simulate_edge(model, controller)
    inference.to_csv("outputs/reports/edge_inference.csv", index=False)

    print(f"Accuracy: {acc:.4f}")
    print("All outputs saved in /outputs/")


if __name__ == "__main__":
    main()
