import matplotlib.pyplot as plt
import pandas as pd
import wepy.basics as we
import numpy as np

file = r"\\ELECTROLYZER\PEM-WE_measurements\2026\467_III_cathode_etching_series_20min\New station\H2 pressures\PEIS_H2_pressures_fit_export_fit_export.csv"

data = pd.read_csv(file)
groups = data.groupby('Flow')
colors = we.get_colors(len(groups))
qs = []
flows = []
pressures = []
for (name, group),color in zip(groups,colors):
    group = group[(group['I_mA']<500) & (group['I_mA']>20)]

    if round(name,3) == round(name-0.02,0)+0.51:
        pressure_str = str(name)[:-1]+'_psi_abs_2'
    elif round(name,3) == round(name,1)+0.01:
        pressure_str = str(name)[:2]+'_psi_abs_2'

    elif round(name,1) == round(name,0):
        pressure_str = str(name)[:2]+'_psi_abs_1'
    else:
        pressure_str = str(name)+'_psi_abs_1'

    pressure_file = we.load_files(r'\\ELECTROLYZER\PEM-WE_measurements\2026\467_III_cathode_etching_series_20min\New station\H2 pressures/','_'+pressure_str,'.csv')[0]
    data_pressure = pd.read_csv(pressure_file)
    pressure = np.mean(data_pressure['pressure'].to_numpy())
    flow = np.mean(data_pressure['mass_flow'].to_numpy())
    print(pressure, flow, name)
    pressures.append(name)
    plt.plot(group['I_mA'], 1/group['R2'],'x',c=color,label=name)
    k,q = np.polyfit(group['I_mA'],1/group['R2'],1)
    plt.plot(group['I_mA'],k*group['I_mA']+q,'--',c=color,)
    qs.append(q)
    flows.append(flow)
plt.xlabel('Current (mA)')
plt.ylabel('Conductance (S)')
plt.legend()
plt.show()

plt.plot(pressures,qs,'x')
k,q = np.polyfit(pressures,qs,1)
plt.plot(pressures,k*np.array(pressures)+q)
plt.show()

plt.plot(pressures,flows,'x')
plt.show()