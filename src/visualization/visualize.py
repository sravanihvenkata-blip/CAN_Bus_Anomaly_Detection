import matplotlib.pyplot as plt
import seaborn as sns
import pandas as pd

def plot_can_messages_scatterplot(data: pd.DataFrame, x_axis: str, y_axis: str, hue: str, title: str, output_path: str):
    """
    Generates and saves a scatterplot of CAN messages.

    Args:
        data (pd.DataFrame): DataFrame containing the CAN message data.
        x_axis (str): The column to use for the x-axis (e.g., 'Timestamp').
        y_axis (str): The column to use for the y-axis (e.g., 'CAN_ID').
        hue (str): The column to use for color-coding the points (e.g., 'Label').
        title (str): The title of the plot.
        output_path (str): The path to save the plot image.
    """
    plt.figure(figsize=(12, 8))
    sns.scatterplot(data=data, x=x_axis, y=y_axis, hue=hue, s=5)  # s=5 for smaller points
    plt.title(title)
    plt.xlabel(x_axis)
    plt.ylabel(y_axis)
    plt.legend(title=hue)
    plt.tight_layout()
    plt.savefig(output_path)
    plt.close()
