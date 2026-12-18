import wepy.basics as we
import matplotlib.pyplot as plt

files = we.load_files(r'\\ELECTROLYZER\PEM-WE_measurements\2026\521_IV_IrCo_50-50+400_nm_Ti\Stability 2A cm-2', 'GEIS', '.mpr')


for i,file in enumerate(files):
    data = we.read_file_safe(file)
    if i<2:
        plt.plot(data['time/s']/86400, data['<Ewe>/V'])
        if i == 1:
            time2 = data['time/s'].iloc[-1]
    else:
        plt.plot((data['time/s'] + time2)/86400, data['<Ewe>/V'])
plt.xlabel('Time (days)', fontsize=14)
plt.ylabel('Cell Voltage at 2.0 A/cm² (V)', fontsize=14)
plt.savefig(r"C:\Users\Herman\OneDrive - Univerzita Karlova\521_E_time_evolution.png", dpi = 300)
plt.show()