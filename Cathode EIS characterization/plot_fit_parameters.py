import pandas as pd
import matplotlib.pyplot as plt
import wepy.basics as we

samples = ['476_fit_export','480_fit_export','453_fit_export','455_fit_export']

files = we.load_files(r'C:\Users\Herman\OneDrive - Univerzita Karlova\katodovy oblouk',samples, extension='.csv',mode='any')
print(files)

for file in files:
    data = pd.read_csv(file, sep=",")
    data = data[data['Ecell_V'] < 1.61]
    data = data[data['Time'] == 3]
    plt.plot(data['I_mA'], 1/data['C1'], label=file.split('\\')[-1].split('.')[0])
plt.legend()
plt.show()