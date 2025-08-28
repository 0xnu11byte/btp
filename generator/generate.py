import json
import random
from pathlib import Path

OUTPUT = Path("data/dnn_models.json")

# ---- Template blocks ----
TEMPLATES = {
    "cnn": [
        {"type": "conv"}, {"type": "batchnorm"}, {"type": "relu"},
        {"type": "conv"}, {"type": "batchnorm"}, {"type": "relu"},
        {"type": "pool"}, {"type": "dropout"},
        {"type": "flatten"}, {"type": "fc"}, {"type": "fc"},
        {"type": "softmax"}
    ],
    "resnet": [
        {"type": "conv"}, {"type": "batchnorm"}, {"type": "relu"},
        {"type": "residual"},
        {"type": "conv"}, {"type": "batchnorm"}, {"type": "relu"},
        {"type": "residual"},
        {"type": "pool"}, {"type": "fc"}, {"type": "softmax"}
    ],
    "mobilenet": [
        {"type": "depthwise"}, {"type": "relu"},
        {"type": "conv"}, {"type": "batchnorm"}, {"type": "relu"},
        {"type": "depthwise"}, {"type": "relu"}, {"type": "pool"},
        {"type": "fc"}, {"type": "softmax"}
    ],
    "mlp": [
        {"type": "fc"}, {"type": "relu"}, {"type": "dropout"},
        {"type": "fc"}, {"type": "relu"}, {"type": "dropout"},
        {"type": "fc"}, {"type": "softmax"}
    ],
    "cnn_rnn": [
        {"type": "conv"}, {"type": "batchnorm"}, {"type": "relu"},
        {"type": "pool"},
        {"type": random.choice(["lstm", "gru"])},
        {"type": "fc"}, {"type": "softmax"}
    ]
}

# ---- Function to slightly vary templates ----
def mutate_layers(layers):
    new_layers = []
    for layer in layers:
        new_layers.append(layer.copy())
        # Random chance to insert dropout after conv/fc
        if layer["type"] in ["conv", "fc"] and random.random() < 0.2:
            new_layers.append({"type": "dropout"})
        # Random chance to replace activation
        if layer["type"] in ["relu", "sigmoid", "tanh"] and random.random() < 0.2:
            new_layers[-1] = {"type": random.choice(["relu", "sigmoid", "tanh"])}
    return new_layers

# ---- Main generator ----
def generate_models(num_models=50):
    models = []
    for i in range(1, num_models + 1):
        arch_type = random.choice(list(TEMPLATES.keys()))
        layers = mutate_layers(TEMPLATES[arch_type])
        model = {
            "id": f"model_{i:03d}",
            "arch_type": arch_type,
            "layers": layers
        }
        models.append(model)
    return models

if __name__ == "__main__":
    NUM_MODELS = 100  # change this to 500 / 1000 for larger dataset
    models = generate_models(NUM_MODELS)

    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    with open(OUTPUT, "w") as f:
        json.dump(models, f, indent=2)

    print(f"✅ Generated {NUM_MODELS} models → {OUTPUT}")
