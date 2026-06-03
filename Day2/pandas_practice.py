import pandas as pd
# Read CSV File
df=pd.read_csv(r"C:\Users\SACHIN VERMA\OneDrive\Desktop\Data_Analyst_Internship\German_FinTechCompanies.csv")
# First 5 Rows
print("\nHead:")
print(df.head())
# Last 5 Rows
print("\nTail:")
print(df.tail())
# Dataset Information
print("\nInfo:")
print(df.info())
# Statistical Summary
print("\nDescribe:")
print(df.describe())