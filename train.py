import numpy as np
from src.data import load_data
from src.mlp import MLP, target_10clase

train_images, train_labels, test_images, test_labels = load_data()

# split in validation si train data
train_images, validate_images = np.split(train_images, [int(0.8 * len(train_images))])
train_labels, validate_labels = np.split(train_labels, [int(0.8 * len(train_labels))])

# convert labels to one-hot
train_labels_one_hot = target_10clase(train_labels)

model = MLP(n_input=784, n_hidden=100, n_output=10, lam=0.0005)
epochs = 30
batch_size = 64
lr = 0.5
for epoch in range(epochs):
    order = np.random.permutation(len(train_images))
    for start in range(0, len(train_images), batch_size):
        end = start + batch_size
        batch_indices = order[start:end]
        batch_input = train_images[batch_indices]
        batch_target = train_labels_one_hot[batch_indices]
        model.train(batch_input, batch_target, lr)

    lr = lr * 0.95  # decay learning rate
    predictions = model.predict(validate_images)
    accuracy = np.mean((predictions) == validate_labels)
    print(f"Epoch {epoch + 1}/{epochs}, Validation Accuracy: {accuracy}")

# testare finala pe date pe care reteaua nu le-a vazut niciodata
test_predictions = model.predict(test_images)
test_accuracy = np.mean(test_predictions == test_labels)
print(f"Test Accuracy: {test_accuracy}")

model.save("models/mlp.npz")
print("Model salvat.")
