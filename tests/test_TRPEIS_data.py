import pandas as pd
import matplotlib.pyplot as plt
from scipy.signal import savgol_filter
import wepy.basics as we

file = r"\\ELECTROLYZER\PEM-WE_measurements\2026\AEM-WE\552_V_Ni_PTL_on_plain_Teflon_mask_on_anode_Piperion60\TRPEIS_jumps\trpeis_at_2V_and_1,2V_for_15s_and_15s_OCV_400p_6fpd_PEIS.txt"
data = pd.read_csv(file, sep="\t")
print(data)
groups = data.groupby('Tech')
colours = we.get_colors(len(groups))
for name, group in groups:
    
    group = group[group['Ewe/V']<1.8]
    y = group['I/mA'].iloc[0:]
    #y = savgol_filter(y, window_length=11, polyorder=2)
    #plt.plot(group['time/s'].iloc[0:], y, color=colours[name])
    plt.plot(group['Re(Z)/Ohm'].iloc[10:], group['-Im(Z)/Ohm'].iloc[10:], color=colours[name])
plt.gca().set_aspect('equal', adjustable='box')
plt.grid()
plt.show()