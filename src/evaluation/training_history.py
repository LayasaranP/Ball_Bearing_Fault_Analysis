import matplotlib.pyplot as plt

def plot_training_history(history):
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10, 4))
    ax1.plot(history.history["loss"],     label="Train loss")
    ax1.plot(history.history["val_loss"], label="Val loss")
    ax1.set_title("Loss"); ax1.legend()

    ax2.plot(history.history["accuracy"],     label="Train acc")
    ax2.plot(history.history["val_accuracy"], label="Val acc")
    ax2.set_title("Accuracy"); ax2.legend()
    plt.tight_layout()
    plt.savefig("training_history.png", dpi=150)
    plt.show()