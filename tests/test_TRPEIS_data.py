import pandas as pd
import matplotlib.pyplot as plt
from scipy.signal import savgol_filter
import wepy.basics as we

file = r"C:\Users\Herman\OneDrive - Univerzita Karlova\TRPEIS paper\Review\Data 476\trpeis_at_1,46V_for_10s_and_20s_OCV_100p_test_PEIS.txt"
data = pd.read_csv(file, sep="\t")
print(data)
groups = data.groupby('Tech')
colours = we.get_colors(len(groups))
for name, group in groups:
    y = group['I/mA']
    #y = savgol_filter(y, window_length=11, polyorder=2)
    plt.plot(group['time/s'], y, color=colours[name])
    plt.grid()
plt.show()