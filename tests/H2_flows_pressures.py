import matplotlib.pyplot as plt
import pandas as pd
import wepy.basics as we
import numpy as np

file = r"\\ELECTROLYZER\PEM-WE_measurements\2026\476_VII_cathode_etching_series_70min\N2 pressures\PEIS_at_N2_flows_fit_export.csv"

data = pd.read_csv(file)
groups = data.groupby('Flow')
colors = we.get_colors(len(groups))
qs = []
flows = []
pressures = []
for (name, group),color in zip(groups,colors):
    pressure_file = we.load_files(r'\\ELECTROLYZER\PEM-WE_measurements\2026\476_VII_cathode_etching_series_70min\N2 pressures/','_'+str(name)+'_sccm','.csv')[0]
    data_pressure = pd.read_csv(pressure_file)
    pressure = np.mean(data_pressure['pressure'].to_numpy())
    print(pressure, pressure_file, name)
    pressures.append(pressure)
    plt.plot(group['I_mA'], 1/group['R1'],'x',c=color,label=name)
    k,q = np.polyfit(group['I_mA'],1/group['R1'],1)
    plt.plot(group['I_mA'],k*group['I_mA']+q,'--',c=color,)
    qs.append(q)
    flows.append(name)
plt.xlabel('Current (mA)')
plt.ylabel('Conductance (S)')
plt.legend()
plt.show()

plt.plot(pressures,qs,'x')
plt.show()

plt.plot(flows,pressures,'x')
plt.show()