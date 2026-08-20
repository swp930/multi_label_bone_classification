import pandas as pd
from sklearn.preprocessing import MultiLabelBinarizer
from torch.utils.data import Dataset

class ImageDataset(Dataset):
    pass

if __name__ == "__main__":
    ds_train = pd.read_csv("./dataset/train/_classes.csv", header=None, names=["filename", "cancer"])
    print(ds_train["cancer"].value_counts())
    
    print("Hello world")