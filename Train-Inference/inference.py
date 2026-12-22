
import numpy as np
import torch


def predict_probabilities(model, dataloader, device):
    """
    Generate prediction probabilities using a trained model.

    Parameters
    ----------
    model : torch.nn.Module
        A trained classification model.
    dataloader : torch.utils.data.DataLoader
        Data loader containing input images.
    device : torch.device or str
        Computing device.

    Returns
    -------
    numpy.ndarray
        Predicted probabilities for the positive class.
    """

    model.eval()
    model.to(device)

    predictions = []

    with torch.no_grad():

        for batch in dataloader:

            if isinstance(batch, (tuple, list)):
                images = batch[0]
            else:
                images = batch

            images = images.to(device)

            outputs = model(images)

            probabilities = torch.sigmoid(outputs)

            predictions.extend(
                probabilities.detach().cpu().numpy().reshape(-1)
            )

    return np.asarray(predictions, dtype=np.float32)


def predict_classes(probabilities, threshold=0.5):
    """
    Convert prediction probabilities into binary labels.
    """

    probabilities = np.asarray(
        probabilities,
        dtype=np.float32
    )

    return (probabilities >= threshold).astype(np.int64)
