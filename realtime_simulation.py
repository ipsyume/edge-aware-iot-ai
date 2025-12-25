import pandas as pd

def simulate_edge(model, controller, steps=48):
    records = []
    for _ in range(steps):
        controller.step(len(controller.log))
        row = controller.log.iloc[-1]
        X = row[["hour", "motion", "ambient_light", "temperature"]].to_frame().T
        pred = int(model.predict(X)[0])
        records.append({**row.to_dict(), "predicted_light_on": pred})
    return pd.DataFrame(records)
