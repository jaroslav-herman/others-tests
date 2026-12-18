import pandas as pd
import wepy.basics as we
import matplotlib.pyplot as plt

file_iv = r"\\ELECTROLYZER\PEM-WE_measurements\2026\467_III_cathode_etching_series_20min\New station\II_Procedure5_SV_H2_flow_monitoring_C01.mpt"
file_flow = r"\\ELECTROLYZER\PEM-WE_measurements\2026\467_III_cathode_etching_series_20min\New station\Alicat_log_SV_2.csv"

data_flow = we.read_file(file_flow, 0, ',')
data_iv = we.read_file(file_iv)

data_flow['timestamp'] = pd.to_datetime(data_flow['timestamp'], format='ISO8601')
time_zero = data_flow['timestamp'].iloc[0]
time = (data_flow['timestamp'] - time_zero).dt.total_seconds()
fig, ax = plt.subplots()
ax1 = ax.twinx()
ax1.plot(time, data_flow['mass_flow'])
ax.set_xlabel('Time from measurement start (s)')
ax1.set_ylabel('Mass Flow (sccm)')

time_zero_iv = pd.to_datetime('2026-12-09T19:55:28.538+01:00', format='ISO8601')
time_shift = (data_flow['timestamp'].iloc[0] - time_zero_iv).total_seconds()
ax.plot(data_iv['time/s'] + time_shift, data_iv['<I>/mA'])
ax.set_ylabel('Current (mA)')
plt.show()
