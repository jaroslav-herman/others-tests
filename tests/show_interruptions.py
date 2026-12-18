import wepy.basics as we
import matplotlib.pyplot as plt

files = [r"\\ELECTROLYZER\PEM-WE_measurements\2026\549_III_Ir_15_1_for_interruptions_S3_N212_BDC1047_none\interruptions constant\III_Procedure1_C01.mpr",
                       r"\\ELECTROLYZER\PEM-WE_measurements\2026\549_III_Ir_15_1_for_interruptions_S3_N212_BDC1047_none\interruptions constant\III_Procedure5_01_PEIS_C02.mpr",
           r"\\ELECTROLYZER\PEM-WE_measurements\2026\549_III_Ir_15_1_for_interruptions_S3_N212_BDC1047_none\interruptions constant\III_Procedure6_C02.mpr",
           r"\\ELECTROLYZER\PEM-WE_measurements\2026\549_III_Ir_15_1_for_interruptions_S3_N212_BDC1047_none\interruptions constant\III_Procedure7_01_PEIS_C02.mpr"]
offset = 0
for i,file in enumerate(files):
    data = we.read_file_safe(file)
    if i%2 == 0:
        label = 'constant'
        color = 'red'
    else:
        label = 'interruptions'
        color = 'blue'
    plt.plot(data['time/s']/3600+offset,data['<I>/mA'],c= color,label = label)
    offset = offset + data['time/s'].iloc[-1]/3600
plt.xlabel('Time (h)')
plt.ylabel('Current at 1.8 V (mA)')
plt.grid()
plt.legend(loc = 'lower right')
plt.show()