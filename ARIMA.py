import pandas as pd
from statsmodels.tsa.arima.model import ARIMA
import pickle

print("Sedang memproses data...")

df = pd.read_excel('AirQuality_Cleaned.xlsx')

mean_co = df.loc[df['CO(GT)'] != -200, 'CO(GT)'].mean()
df['CO(GT)'] = df['CO(GT)'].replace(-200, mean_co)

data_train = df['CO(GT)']

print("Sedang melatih model ARIMA(1,0,1)...")
model = ARIMA(data_train, order=(1,0,1))
model_fit = model.fit()

with open('model_arima.pkl', 'wb') as f:
    pickle.dump(model_fit, f)

print("SUKSES! Model berhasil disimpan sebagai 'model_arima.pkl'")