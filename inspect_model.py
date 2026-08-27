import joblib


MODEL_PATH = "model/payment_likelihood_model_v2.joblib"


print("=" * 70)
print("COLLECTIQ V2 MODEL INSPECTION")
print("=" * 70)


print("\nLoading model...")


model = joblib.load(MODEL_PATH)


print("\nMODEL TYPE")
print("-" * 70)

print(type(model))


print("\nMODEL STEPS")
print("-" * 70)

if hasattr(model, "named_steps"):

    for name, step in model.named_steps.items():

        print(
            f"{name}: "
            f"{type(step).__name__}"
        )


print("\nMODEL PARAMETERS")
print("-" * 70)

if hasattr(model, "get_params"):

    params = model.get_params()

    for key in params:

        if key in [
            "classifier",
            "model",
            "regressor",
            "estimator"
        ]:

            print(
                key,
                "=>",
                params[key]
            )


print("\nINPUT FEATURES")
print("-" * 70)


if hasattr(model, "feature_names_in_"):

    print(
        list(model.feature_names_in_)
    )


elif hasattr(model, "named_steps"):

    found = False

    for name, step in model.named_steps.items():

        if hasattr(
            step,
            "feature_names_in_"
        ):

            print(
                list(
                    step.feature_names_in_
                )
            )

            found = True

            break

    if not found:

        print(
            "Feature names not directly "
            "available on the pipeline."
        )

else:

    print(
        "Feature names not directly "
        "available."
    )


print("\n" + "=" * 70)
print("INSPECTION COMPLETE")
print("=" * 70)