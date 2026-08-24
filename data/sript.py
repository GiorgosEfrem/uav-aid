import pandas as pd

dataframe = pd.read_csv(r"C:\Users\User\OneDrive\Documents\VScode Projects\uav-aid\data\public_100_ids.csv")

dataframe = dataframe['Wing_ID']

dataframe.to_csv(r"C:\Users\User\OneDrive\Documents\VScode Projects\uav-aid\data\public_100_ids.csv", index=False)