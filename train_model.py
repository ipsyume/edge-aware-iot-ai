from sklearn.tree import DecisionTreeClassifier
from sklearn.model_selection import train_test_split

def train(df):
    X = df[["hour", "motion", "ambient_light", "temperature"]]
    y = df["light_on"]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, stratify=y, random_state=42
    )

    model = DecisionTreeClassifier(
        max_depth=4,
        min_samples_leaf=20,
        random_state=42
    )
    model.fit(X_train, y_train)

    return model, X_test, y_test
